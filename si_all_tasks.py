import csv
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.metrics import f1_score
from tqdm.auto import tqdm
from models import BertWithAdapters
from config import *
from data.preprocessing import (
    load_tokenized_dataset,
    create_dataloaders_from_tokenized,
)


# ============================================================
# Experiment settings
# ============================================================

# Deliberately short first run, as requested.
EXPERIMENT_EPOCHS = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_GPUS = torch.cuda.device_count()

# ============================================================
# Create output directories
# ============================================================

for directory in (
    RESULTS_DIR,
    CHECKPOINT_DIR,
    HISTORY_DIR,
    HEAD_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# Reproducibility and utilities
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def clone_state_dict_to_cpu(module):
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

# ============================================================
# Model setup and SI-aware checkpointing
# ============================================================

def initialize_model():
    model = BertWithAdapters(
        model_name=MODEL_NAME,
        bottleneck_dim=BOTTLENECK_DIM,
        num_labels=NUM_LABELS,
    )

    # Freeze the full BERT stack, then unfreeze only its adapters.
    for param in model.bert.parameters():
        param.requires_grad = False

    for adapter in model.iter_adapters():
        for param in adapter.parameters():
            param.requires_grad = True

    # The one classifier remains trainable.
    for param in model.classifier.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)

    if NUM_GPUS > 1:
        print(f"Using DataParallel across {NUM_GPUS} GPUs.")
        model = nn.DataParallel(model)

    return model


def save_training_checkpoint(model, path, metadata):
    """
    Save adapter weights + all SI buffers + the current classifier.
    Frozen pretrained BERT weights are not duplicated.
    """
    base = unwrap_model(model)

    checkpoint = {
        "adapters": [
            clone_state_dict_to_cpu(adapter)
            for adapter in base.iter_adapters()
        ],
        "classifier": clone_state_dict_to_cpu(base.classifier),
        "metadata": metadata,
    }

    torch.save(checkpoint, path)


def load_training_checkpoint(model, path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    base = unwrap_model(model)

    adapters_state = checkpoint["adapters"]
    if len(adapters_state) != base.num_layers:
        raise RuntimeError("Checkpoint adapter count does not match model.")

    for adapter, state in zip(base.iter_adapters(), adapters_state):
        adapter.load_state_dict(state)

    base.classifier.load_state_dict(checkpoint["classifier"])
    return checkpoint.get("metadata", {})


def reset_classifier(model):
    """
    Manually reinitialize the existing classifier.
    The model class itself is not changed between tasks.
    """
    base = unwrap_model(model)

    base.classifier.reset_parameters()

    for param in base.classifier.parameters():
        param.requires_grad = True


def save_adapter_state(model, path):
    base = unwrap_model(model)
    torch.save(
        [
            clone_state_dict_to_cpu(adapter)
            for adapter in base.iter_adapters()
        ],
        path,
    )


# ============================================================
# Data and evaluation
# ============================================================

criterion = nn.CrossEntropyLoss()


def load_task_loaders(task_name):
    task_data = load_tokenized_dataset(
        task_name=task_name,
        data_dir=DATA_DIR,
    )

    loaders = create_dataloaders_from_tokenized(
        train_dataset=task_data["train"],
        val_dataset=task_data["validation"],
        test_dataset=task_data["test"],
        batch_size=BATCH_SIZE,
    )

    return loaders


def run_epoch(model, loader, optimizer=None, description=None):
    training = optimizer is not None
    base = unwrap_model(model)

    if training:
        model.train()

        # Disable dropout in the frozen BERT backbone.
        # Adapters themselves contain no dropout.
        base.bert.eval()
    else:
        model.eval()

    total_loss = 0.0
    total_ce = 0.0
    total_si = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []

    synchronize()
    start_time = time.perf_counter()

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        progress = tqdm(
            loader,
            desc=description or ("Train" if training else "Evaluation"),
            leave=False,
        )

        for batch in progress:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            ce_loss = criterion(logits, labels)

            if training:
                si_loss = base.si_penalty()
                loss = ce_loss + SI_LAMBDA * si_loss

                loss.backward()

                trainable_params = [
                    param
                    for group in optimizer.param_groups
                    for param in group["params"]
                ]

                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    max_norm=GRADIENT_CLIP_NORM,
                )

                optimizer.step()

                # Accumulate after the optimizer update, while gradients
                # from this batch are still available.
                base.si_accumulate_step()

                total_si += si_loss.detach().item() * labels.size(0)
            else:
                loss = ce_loss

            predictions = logits.argmax(dim=1)
            batch_size = labels.size(0)

            total_loss += loss.detach().item() * batch_size
            total_ce += ce_loss.detach().item() * batch_size
            correct += (predictions == labels).sum().item()
            total += batch_size

            all_predictions.extend(predictions.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

            progress.set_postfix({
                "loss": f"{total_loss / total:.4f}",
                "acc": f"{correct / total:.4f}",
            })

    synchronize()
    elapsed = time.perf_counter() - start_time

    return {
        "loss": total_loss / total,
        "ce_loss": total_ce / total,
        "si_penalty": total_si / total if training else 0.0,
        "accuracy": correct / total,
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0,
        ),
        "time_seconds": elapsed,
    }


# ============================================================
# Task training and retention evaluation
# ============================================================

def train_one_task(model, task_name, task_index, loaders):
    print("\n" + "=" * 72)
    print(f"TRAINING TASK {task_index + 1}/{len(TASKS)}: {task_name.upper()}")
    print("=" * 72)

    set_seed(SEED + task_index)

    # Fresh classifier for this task; adapters and SI state are retained.
    reset_classifier(model)

    base = unwrap_model(model)
    base.si_begin_task()

    trainable_parameters = [
        param for param in model.parameters()
        if param.requires_grad
    ]

    optimizer = AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_accuracy = -float("inf")
    best_epoch = None
    history = []

    checkpoint_path = CHECKPOINT_DIR / f"{task_name}_best.pt"

    for epoch in range(1, EXPERIMENT_EPOCHS + 1):
        print(f"\n--- {task_name} | Epoch {epoch}/{EXPERIMENT_EPOCHS} ---")

        train_metrics = run_epoch(
            model,
            loaders["train"],
            optimizer=optimizer,
            description=f"{task_name} | Train | {epoch}",
        )

        val_metrics = run_epoch(
            model,
            loaders["validation"],
            description=f"{task_name} | Validation | {epoch}",
        )

        improved = val_metrics["accuracy"] > best_val_accuracy

        if improved:
            best_val_accuracy = val_metrics["accuracy"]
            best_epoch = epoch

            save_training_checkpoint(
                model,
                checkpoint_path,
                metadata={
                    "task": task_name,
                    "epoch": epoch,
                    "validation_accuracy": best_val_accuracy,
                },
            )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "is_best": improved,
        }
        history.append(record)

        print(
            f"Train | loss {train_metrics['loss']:.4f} "
            f"(CE {train_metrics['ce_loss']:.4f}, "
            f"SI {train_metrics['si_penalty']:.6f}) "
            f"| acc {train_metrics['accuracy']:.4f} "
            f"| macro-F1 {train_metrics['macro_f1']:.4f}"
        )
        print(
            f"Val   | loss {val_metrics['loss']:.4f} "
            f"| acc {val_metrics['accuracy']:.4f} "
            f"| macro-F1 {val_metrics['macro_f1']:.4f}"
        )

    # Restore the best validation epoch, including its task-local SI omega.
    print(f"\nRestoring best {task_name} checkpoint (epoch {best_epoch}).")
    load_training_checkpoint(model, checkpoint_path)

    # Consolidate from the restored best checkpoint, not the final epoch.
    base.si_consolidate(xi=SI_XI)

    # Save the task's classifier separately for later retention evaluation.
    head_state = clone_state_dict_to_cpu(base.classifier)
    head_path = HEAD_DIR / f"{task_name}_classifier.pt"
    torch.save(head_state, head_path)

    # Save adapters including consolidated importance/reference buffers.
    consolidated_adapter_path = (
        CHECKPOINT_DIR / f"adapters_after_{task_name}.pt"
    )
    save_adapter_state(model, consolidated_adapter_path)

    history_path = HISTORY_DIR / f"{task_name}_history.json"
    save_json(history, history_path)

    print(
        f"\n{task_name.upper()} complete | "
        f"best epoch {best_epoch} | "
        f"best validation accuracy {best_val_accuracy:.4f}"
    )

    return {
        "task": task_name,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "head_state": head_state,
        "history": history,
        "checkpoint": str(checkpoint_path),
        "head_checkpoint": str(head_path),
        "adapter_checkpoint": str(consolidated_adapter_path),
    }


def evaluate_seen_tasks(model, seen_tasks, all_loaders, accuracy_matrix, f1_matrix):
    """
    Evaluate the current shared adapters on every task seen so far.

    Each task is evaluated using its own saved classifier weights.
    The shared model classifier is restored to the latest task's head
    after the evaluation sweep.
    """
    base = unwrap_model(model)

    latest_task = seen_tasks[-1]
    latest_head = seen_tasks[-1]["head_state"]

    print("\n" + "-" * 72)
    print(f"RETENTION EVALUATION AFTER {latest_task['task'].upper()}")
    print("-" * 72)

    for previous_index, task_record in enumerate(seen_tasks):
        task_name = task_record["task"]

        base.classifier.load_state_dict(task_record["head_state"])

        metrics = run_epoch(
            model,
            all_loaders[task_name]["test"],
            description=f"Test | {task_name}",
        )

        accuracy_matrix[len(seen_tasks) - 1][previous_index] = metrics["accuracy"]
        f1_matrix[len(seen_tasks) - 1][previous_index] = metrics["macro_f1"]

        print(
            f"{task_name:18s} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f}"
        )

    # Leave the model with the latest task's classifier loaded.
    base.classifier.load_state_dict(latest_head)


# ============================================================
# Matrix persistence and display
# ============================================================

def save_matrix(matrix, filename):
    path = RESULTS_DIR / filename

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["after_training"] + TASKS)

        for row_index, row in enumerate(matrix):
            writer.writerow(
                [TASKS[row_index]]
                + ["" if value is None else f"{value:.6f}" for value in row]
            )


def print_matrix(matrix, title):
    print("\n" + title)
    print("-" * 88)

    print(f"{'After task':18s}", end="")
    for task in TASKS:
        print(f"{task[:12]:>14s}", end="")
    print()

    for row_index, row in enumerate(matrix):
        print(f"{TASKS[row_index]:18s}", end="")

        for value in row:
            display = "---" if value is None else f"{value:.4f}"
            print(f"{display:>14s}", end="")

        print()


# ============================================================
# Main experiment
# ============================================================

def main():
    set_seed(SEED)

    print("=" * 72)
    print("SYNAPTIC INTELLIGENCE — SEQUENTIAL ADAPTER EXPERIMENT")
    print("=" * 72)
    print("Device:", DEVICE)
    print("GPUs:", NUM_GPUS)
    print("Tasks:", TASKS)
    print("Epochs per task:", EXPERIMENT_EPOCHS)
    print("SI lambda:", SI_LAMBDA)
    print("SI xi:", SI_XI)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Results:", RESULTS_DIR)

    if NUM_GPUS:
        for gpu_index in range(NUM_GPUS):
            print(f"GPU {gpu_index}: {torch.cuda.get_device_name(gpu_index)}")

    # Load all task loaders once. This also makes earlier test loaders
    # available for the lower-triangular retention evaluation.
    all_loaders = {}

    for task_name in TASKS:
        print(f"\nLoading tokenized data for {task_name}...")
        all_loaders[task_name] = load_task_loaders(task_name)

    print("\nInitializing one shared BERT + adapter model...")
    model = initialize_model()

    base = unwrap_model(model)

    total_params = sum(p.numel() for p in base.parameters())
    trainable_params = sum(p.numel() for p in base.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
    print(f"Number of adapters: {base.num_layers}")

    accuracy_matrix = [
        [None for _ in TASKS]
        for _ in TASKS
    ]
    f1_matrix = [
        [None for _ in TASKS]
        for _ in TASKS
    ]

    seen_tasks = []
    experiment_start = time.perf_counter()

    for task_index, task_name in enumerate(TASKS):
        task_record = train_one_task(
            model=model,
            task_name=task_name,
            task_index=task_index,
            loaders=all_loaders[task_name],
        )

        seen_tasks.append(task_record)

        evaluate_seen_tasks(
            model=model,
            seen_tasks=seen_tasks,
            all_loaders=all_loaders,
            accuracy_matrix=accuracy_matrix,
            f1_matrix=f1_matrix,
        )

        # Persist partial matrices after every task, so results survive
        # an interrupted experiment.
        save_matrix(accuracy_matrix, "retention_accuracy_matrix.csv")
        save_matrix(f1_matrix, "retention_macro_f1_matrix.csv")

        save_json(
            {
                "TASKS": TASKS,
                "accuracy_matrix": accuracy_matrix,
                "macro_f1_matrix": f1_matrix,
                "si_lambda": SI_LAMBDA,
                "si_xi": SI_XI,
                "epochs_per_task": EXPERIMENT_EPOCHS,
            },
            RESULTS_DIR / "retention_matrices.json",
        )

    synchronize()
    total_time = time.perf_counter() - experiment_start

    print_matrix(accuracy_matrix, "RETENTION MATRIX — TEST ACCURACY")
    print_matrix(f1_matrix, "RETENTION MATRIX — TEST MACRO-F1")

    diagonal_accuracy = [
        accuracy_matrix[i][i]
        for i in range(len(TASKS))
    ]
    diagonal_f1 = [
        f1_matrix[i][i]
        for i in range(len(TASKS))
    ]

    summary = {
        "TASKS": TASKS,
        "epochs_per_task": EXPERIMENT_EPOCHS,
        "si_lambda": SI_LAMBDA,
        "si_xi": SI_XI,
        "accuracy_matrix": accuracy_matrix,
        "macro_f1_matrix": f1_matrix,
        "diagonal_accuracy": diagonal_accuracy,
        "diagonal_macro_f1": diagonal_f1,
        "mean_diagonal_accuracy": float(np.mean(diagonal_accuracy)),
        "mean_diagonal_macro_f1": float(np.mean(diagonal_f1)),
        "total_experiment_time_seconds": total_time,
    }

    save_json(summary, RESULTS_DIR / "experiment_summary.json")

    print("\n" + "=" * 72)
    print("SI EXPERIMENT COMPLETE")
    print("=" * 72)
    print(f"Mean diagonal test accuracy: {summary['mean_diagonal_accuracy']:.4f}")
    print(f"Mean diagonal test macro-F1: {summary['mean_diagonal_macro_f1']:.4f}")
    print(f"Total experiment time: {total_time:.2f}s")
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
