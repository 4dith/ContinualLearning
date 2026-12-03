import os
import time
import json
import csv
import shutil
import random

import numpy as np
from sklearn.metrics import f1_score
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.optim import AdamW

from data.preprocessing import (
    load_tokenized_dataset,
    create_dataloaders_from_tokenized
)

from models import BertWithAdapters
from config import *

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)


# ==================================================
# Device configuration
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

num_gpus = torch.cuda.device_count()

print("=" * 60)
print("SAFM INDEPENDENT BASELINES")
print("=" * 60)

print("Device:", device)
print("Available GPUs:", num_gpus)

if num_gpus > 0:
    for i in range(num_gpus):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")


# ==================================================
# Reproducibility
# ==================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize():
    """Synchronize CUDA before measuring elapsed time."""

    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ==================================================
# Checkpoint utilities
# ==================================================

def get_base_model(model):
    """
    Returns the underlying model, whether or not
    it is wrapped in DataParallel.
    """

    if isinstance(model, nn.DataParallel):
        return model.module

    return model


def get_trainable_state_dict(model):
    """
    Saves only trainable parameters.

    The BERT backbone is frozen, so there is no
    reason to repeatedly save its pretrained weights.
    """

    base_model = get_base_model(model)

    trainable_names = {
        name
        for name, param in base_model.named_parameters()
        if param.requires_grad
    }

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in base_model.state_dict().items()
        if name in trainable_names
    }


def save_checkpoint(model, path, metadata=None):
    """
    Saves adapters and classifier, together with
    optional checkpoint metadata.
    """

    checkpoint = {
        "trainable_state_dict": get_trainable_state_dict(model),
        "metadata": metadata or {}
    }

    torch.save(checkpoint, path)


def load_checkpoint(model, path):
    """
    Loads the trainable parameters into a freshly
    initialized model.

    Frozen BERT parameters remain loaded from the
    original pretrained checkpoint.
    """

    checkpoint = torch.load(
        path,
        map_location="cpu"
    )

    base_model = get_base_model(model)

    base_model.load_state_dict(
        checkpoint["trainable_state_dict"],
        strict=False
    )

    return checkpoint.get("metadata", {})


# ==================================================
# Model initialization
# ==================================================

def initialize_model():
    """
    Creates a fresh BERT-with-adapters model.

    Every task receives:
      - A fresh set of adapters.
      - A fresh classification head.
      - The same pretrained BERT initialization.
    """

    model = BertWithAdapters(
        model_name=MODEL_NAME,
        bottleneck_dim=BOTTLENECK_DIM,
        num_labels=NUM_LABELS
    )

    # Freeze the entire BERT backbone first.
    for param in model.bert.parameters():
        param.requires_grad = False

    # Unfreeze only the adapters.
    for name, param in model.bert.named_parameters():
        if ".adapter." in name:
            param.requires_grad = True

    # Keep the classification head trainable.
    for param in model.classifier.parameters():
        param.requires_grad = True
        
    model = model.to(device)

    # Use DataParallel when multiple GPUs are available.
    if num_gpus > 1:
        print(f"Using DataParallel across {num_gpus} GPUs.")

        model = nn.DataParallel(model)

    return model


# ==================================================
# Training and evaluation
# ==================================================

criterion = nn.CrossEntropyLoss()


def run_epoch(model, loader, optimizer=None, description=None):
    """
    Runs one training or evaluation epoch.

    Returns:
        loss
        accuracy
        macro_f1
        optimizer_updates
        elapsed_time
    """

    training = optimizer is not None

    if training:
        model.train()

        # Keep the frozen BERT backbone in evaluation mode.
        # This disables dropout in the frozen backbone.
        base_model = get_base_model(model)
        base_model.bert.eval()

    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    optimizer_updates = 0

    synchronize()
    start_time = time.perf_counter()

    context = (
        torch.enable_grad()
        if training
        else torch.no_grad()
    )

    with context:

        progress_bar = tqdm(
            loader,
            desc=description or (
                "Training" if training else "Evaluating"
            ),
            leave=False
        )

        for batch in progress_bar:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            token_type_ids = batch.get("token_type_ids")

            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )

            loss = criterion(logits, labels)

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    [
                        param
                        for group in optimizer.param_groups
                        for param in group["params"]
                    ],
                    max_norm=GRADIENT_CLIP_NORM
                )

                optimizer.step()

                optimizer_updates += 1

            predictions = torch.argmax(logits, dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

            all_labels.extend(
                labels.detach().cpu().tolist()
            )

            progress_bar.set_postfix({
                "loss": f"{total_loss / total:.4f}",
                "acc": f"{correct / total:.4f}",
                "updates": optimizer_updates
            })

    synchronize()
    elapsed_time = time.perf_counter() - start_time

    average_loss = total_loss / total
    accuracy = correct / total

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "optimizer_updates": optimizer_updates,
        "time_seconds": elapsed_time
    }


# ==================================================
# Train one independent task
# ==================================================

def train_task(task_name, task_index):

    print("\n\n" + "=" * 60)
    print(f"STARTING TASK: {task_name.upper()}")
    print("=" * 60)

    task_start = time.perf_counter()

    # Use a different, reproducible seed for each task.
    set_seed(SEED + task_index)

    task_checkpoint_dir = os.path.join(
        CHECKPOINT_DIR,
        task_name
    )

    local_maxima_dir = os.path.join(
        task_checkpoint_dir,
        "local_maxima"
    )

    os.makedirs(local_maxima_dir, exist_ok=True)

    best_checkpoint_path = os.path.join(
        task_checkpoint_dir,
        "best.pt"
    )

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------

    print(f"\nLoading {task_name}...")

    data_start = time.perf_counter()

    task_data = load_tokenized_dataset(
        task_name=task_name,
        data_dir=DATA_DIR
    )

    loaders = create_dataloaders_from_tokenized(
        train_dataset=task_data["train"],
        val_dataset=task_data["validation"],
        test_dataset=task_data["test"],
        batch_size=BATCH_SIZE
    )

    train_loader = loaders["train"]
    val_loader = loaders["validation"]
    test_loader = loaders["test"]

    data_loading_time = time.perf_counter() - data_start

    print(f"Data loading time: {data_loading_time:.2f}s")

    # --------------------------------------------------
    # Initialize model
    # --------------------------------------------------

    print("\nInitializing fresh model...")

    synchronize()
    model_start = time.perf_counter()

    model = initialize_model()

    synchronize()
    model_initialization_time = (
        time.perf_counter() - model_start
    )

    total_params = sum(
        param.numel()
        for param in get_base_model(model).parameters()
    )

    trainable_params = sum(
        param.numel()
        for param in get_base_model(model).parameters()
        if param.requires_grad
    )

    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(
        f"Trainable percentage: "
        f"{100 * trainable_params / total_params:.2f}%"
    )

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    trainable_parameters = [
        param
        for param in model.parameters()
        if param.requires_grad
    ]

    optimizer = AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # --------------------------------------------------
    # Early stopping state
    # --------------------------------------------------

    best_val_accuracy = -float("inf")

    # Separate threshold for patience.
    # This prevents tiny improvements from resetting patience.
    best_for_patience = -float("inf")

    epochs_without_improvement = 0

    best_epoch = None

    total_optimizer_updates = 0
    best_optimizer_updates = 0

    cumulative_train_time = 0.0
    cumulative_epoch_wall_time = 0.0
    best_train_time = 0.0
    best_epoch_wall_time = 0.0


    history = []
    local_maxima = []

    # Rolling checkpoint stores the preceding epoch's
    # trainable parameters until the next epoch tells us
    # whether that epoch was a local maximum.
    rolling_checkpoint_path = os.path.join(
        task_checkpoint_dir,
        "rolling_previous_epoch.pt"
    )

    previous_val_accuracy = None
    previous_previous_val_accuracy = None
    previous_epoch = None

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    print("\nStarting training...")

    synchronize()
    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        print(f"\n--- Epoch {epoch}/{MAX_EPOCHS} ---")

        epoch_start = time.perf_counter()

        # Training stage.
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            description=f"{task_name} | Epoch {epoch} | Train"
        )

        total_optimizer_updates += (
            train_metrics["optimizer_updates"]
        )

        cumulative_train_time += train_metrics["time_seconds"]

        # Validation stage.
        val_metrics = run_epoch(
            model,
            val_loader,
            description=f"{task_name} | Epoch {epoch} | Validation"
        )

        epoch_time = time.perf_counter() - epoch_start
        cumulative_epoch_wall_time += epoch_time

        val_accuracy = val_metrics["accuracy"]

        # --------------------------------------------------
        # Save the best checkpoint
        # --------------------------------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch

            # Capture statistics at this best epoch.
            best_optimizer_updates = total_optimizer_updates
            best_train_time = cumulative_train_time
            best_epoch_wall_time = cumulative_epoch_wall_time

            save_checkpoint(
                model,
                best_checkpoint_path,
                metadata={
                    "task": task_name,
                    "epoch": epoch,
                    "validation_accuracy": val_accuracy
                }
            )

            print("New best validation checkpoint saved.")

        # --------------------------------------------------
        # Local maximum detection
        # --------------------------------------------------

        # A local maximum is detected when the preceding
        # epoch's validation accuracy is at least as high
        # as the epoch before it, and strictly higher than
        # the current epoch.
        #
        # We need one epoch of lookahead to establish this.

        current_checkpoint_path = os.path.join(
            task_checkpoint_dir,
            "rolling_current_epoch.pt"
        )

        save_checkpoint(
            model,
            current_checkpoint_path,
            metadata={
                "task": task_name,
                "epoch": epoch,
                "validation_accuracy": val_accuracy
            }
        )

        if (
            previous_val_accuracy is not None
            and previous_previous_val_accuracy is not None
            and previous_val_accuracy >= previous_previous_val_accuracy
            and previous_val_accuracy > val_accuracy
        ):

            local_max_epoch = previous_epoch

            local_max_path = os.path.join(
                local_maxima_dir,
                f"epoch_{local_max_epoch:02d}.pt"
            )

            shutil.copy2(
                rolling_checkpoint_path,
                local_max_path
            )

            local_maxima.append({
                "epoch": local_max_epoch,
                "validation_accuracy": previous_val_accuracy,
                "checkpoint": local_max_path
            })

            print(
                f"Local maximum detected at epoch "
                f"{local_max_epoch}: "
                f"{previous_val_accuracy:.4f}"
            )

        # Move the current checkpoint into the rolling
        # previous-epoch position.
        os.replace(
            current_checkpoint_path,
            rolling_checkpoint_path
        )

        previous_previous_val_accuracy = previous_val_accuracy
        previous_val_accuracy = val_accuracy
        previous_epoch = epoch

        # --------------------------------------------------
        # Early stopping
        # --------------------------------------------------

        significant_improvement = (
            val_accuracy >= best_for_patience + MIN_DELTA
        )

        if significant_improvement:

            best_for_patience = val_accuracy
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        # --------------------------------------------------
        # Record epoch diagnostics
        # --------------------------------------------------

        epoch_record = {
            "epoch": epoch,

            "train": train_metrics,
            "validation": val_metrics,

            "epoch_wall_time_seconds": epoch_time,

            "cumulative_optimizer_updates": total_optimizer_updates,
            "cumulative_train_time_seconds": cumulative_train_time,
            "cumulative_epoch_wall_time_seconds": cumulative_epoch_wall_time,

            "epochs_without_significant_improvement":
                epochs_without_improvement,

            "is_new_best": epoch == best_epoch
        }

        history.append(epoch_record)

        # --------------------------------------------------
        # Display epoch summary
        # --------------------------------------------------

        print(
            f"\nTrain | "
            f"Loss: {train_metrics['loss']:.4f} | "
            f"Accuracy: {train_metrics['accuracy']:.4f} | "
            f"Macro F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val   | "
            f"Loss: {val_metrics['loss']:.4f} | "
            f"Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        print(
            f"Updates this epoch: "
            f"{train_metrics['optimizer_updates']}"
        )

        print(
            f"Cumulative updates: "
            f"{total_optimizer_updates}"
        )

        print(
            f"Train time: {train_metrics['time_seconds']:.2f}s | "
            f"Validation time: {val_metrics['time_seconds']:.2f}s | "
            f"Epoch time: {epoch_time:.2f}s"
        )

        print(
            f"Patience: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )

        # Save history after every epoch, so diagnostic
        # information survives an interrupted run.
        history_path = os.path.join(
            HISTORY_DIR,
            f"{task_name}_history.json"
        )

        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping triggered after "
                f"{epoch} epochs."
            )

            break

    synchronize()
    training_time = time.perf_counter() - training_start

    # Remove temporary rolling checkpoint.
    if os.path.exists(rolling_checkpoint_path):
        os.remove(rolling_checkpoint_path)

    # --------------------------------------------------
    # Load best checkpoint
    # --------------------------------------------------

    print("\nRestoring best validation checkpoint...")

    best_metadata = load_checkpoint(
        model,
        best_checkpoint_path
    )

    # --------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------

    print("\nEvaluating best model on test set...")

    test_metrics = run_epoch(
        model,
        test_loader,
        description=f"{task_name} | Final Test"
    )

    # --------------------------------------------------
    # Task summary
    # --------------------------------------------------

    task_wall_time = time.perf_counter() - task_start

    summary = {
        "task": task_name,

        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,

        "test_loss": test_metrics["loss"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],

        # Statistics at best checkpoint.
        "best_optimizer_updates": best_optimizer_updates,
        "best_train_time_seconds": best_train_time,
        "best_epoch_wall_time_seconds": best_epoch_wall_time,

        # Statistics for the complete training run.
        "total_optimizer_updates": total_optimizer_updates,
        "epochs_completed": len(history),

        "data_loading_time_seconds": data_loading_time,
        "model_initialization_time_seconds": model_initialization_time,

        "training_time_seconds": training_time,
        "total_train_epoch_time_seconds": cumulative_train_time,

        "test_evaluation_time_seconds":
            test_metrics["time_seconds"],

        "task_wall_time_seconds": task_wall_time,

        "local_maxima": local_maxima,

        "best_checkpoint": best_checkpoint_path
    }

    # Save task summary.
    summary_path = os.path.join(
        RESULTS_DIR,
        f"{task_name}_summary.json"
    )

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    # --------------------------------------------------
    # Display final task results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print(f"{task_name.upper()} BASELINE RESULTS")
    print("=" * 60)

    print(f"Best epoch:                {best_epoch}")
    print(f"Best validation accuracy:  {best_val_accuracy:.4f}")

    print(f"Test accuracy:             {test_metrics['accuracy']:.4f}")
    print(f"Test macro F1:              {test_metrics['macro_f1']:.4f}")

    print("\n--- Cost at Best Checkpoint ---")
    print(f"Optimizer updates:         {best_optimizer_updates}")
    print(f"Training time:              {best_train_time:.2f}s")
    print(f"Epoch time (train + val):   {best_epoch_wall_time:.2f}s")

    print("\n--- Complete Training Run ---")
    print(f"Optimizer updates:         {total_optimizer_updates}")
    print(f"Training-only time:         {cumulative_train_time:.2f}s")
    print(f"Training loop wall time:    {training_time:.2f}s")
    print(f"Total task time:            {task_wall_time:.2f}s")

    print(f"\nLocal maxima detected:      {len(local_maxima)}")
    print("Best checkpoint:", best_checkpoint_path)

    return summary


# ==================================================
# Run all five independent baselines
# ==================================================

all_summaries = []

for task_index, task_name in enumerate(TASKS):

    summary = train_task(
        task_name=task_name,
        task_index=task_index
    )

    all_summaries.append(summary)


# ==================================================
# Aggregate results
# ==================================================

print("\n\n" + "=" * 60)
print("ALL BASELINE RESULTS")
print("=" * 60)

summary_json_path = os.path.join(
    RESULTS_DIR,
    "all_baseline_results.json"
)

with open(summary_json_path, "w") as f:
    json.dump(all_summaries, f, indent=4)


# Save a compact CSV summary.
summary_csv_path = os.path.join(
    RESULTS_DIR,
    "all_baseline_results.csv"
)

csv_fields = [
    "task",
    "best_epoch",
    "best_validation_accuracy",
    "test_accuracy",
    "test_macro_f1",

    # Cost at best checkpoint
    "best_optimizer_updates",
    "best_train_time_seconds",
    "best_epoch_wall_time_seconds",

    # Complete training run
    "total_optimizer_updates",
    "epochs_completed",
    "total_train_epoch_time_seconds",
    "training_time_seconds",
    "task_wall_time_seconds"
]

with open(summary_csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=csv_fields
    )

    writer.writeheader()

    for summary in all_summaries:

        writer.writerow({
            field: summary[field]
            for field in csv_fields
        })


# --------------------------------------------------
# Aggregate baseline metrics
# --------------------------------------------------

average_accuracy = np.mean([
    summary["test_accuracy"]
    for summary in all_summaries
])

average_macro_f1 = np.mean([
    summary["test_macro_f1"]
    for summary in all_summaries
])

average_best_updates = np.mean([
    summary["best_optimizer_updates"]
    for summary in all_summaries
])

average_total_updates = np.mean([
    summary["total_optimizer_updates"]
    for summary in all_summaries
])

total_best_train_time = sum([
    summary["best_train_time_seconds"]
    for summary in all_summaries
])

total_training_time = sum([
    summary["training_time_seconds"]
    for summary in all_summaries
])

total_train_only_time = sum([
    summary["total_train_epoch_time_seconds"]
    for summary in all_summaries
])

print("\n" + "=" * 60)
print("AGGREGATE BASELINE RESULTS")
print("=" * 60)

print(f"Average test accuracy: {average_accuracy:.4f}")
print(f"Average test macro F1: {average_macro_f1:.4f}")

print(f"Average updates to best checkpoint: {average_best_updates:.1f}")
print(f"Average total updates per task:      {average_total_updates:.1f}")

print(f"Training time to best checkpoints:   {total_best_train_time:.2f}s")
print(f"Total train-only time:               {total_train_only_time:.2f}s")
print(f"Total training-loop wall time:       {total_training_time:.2f}s")

print("\nResults saved to:", RESULTS_DIR)
print("Summary JSON:", summary_json_path)
print("Summary CSV:", summary_csv_path)