import os
import time
import json
import csv
import random
import shutil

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

from models import BertWithAdapterBank
from config import *


# ============================================================
# Experiment configuration
# ============================================================

EXPERIMENT_NAME = "SAFM"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)


# ============================================================
# Device configuration
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

num_gpus = torch.cuda.device_count()

print("=" * 70)
print("SAFM CONTINUAL LEARNING EXPERIMENT")
print("=" * 70)

print("Device:", device)
print("Available GPUs:", num_gpus)

if num_gpus > 0:
    for i in range(num_gpus):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")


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


def get_base_model(model):
    if isinstance(model, nn.DataParallel):
        return model.module

    return model


def get_trainable_parameters(model):
    return [
        param
        for param in model.parameters()
        if param.requires_grad
    ]


def get_search_optimizer(model):
    """
    Creates an AdamW optimizer with separate parameter groups:
    - Adapter and classifier parameters: baseline learning rate.
    - Architecture-search logits (ita): higher learning rate, no weight decay.
    """
    base = get_base_model(model)

    ita_params = [
        layer.ita
        for layer in base.iter_layers()
        if layer.ita is not None and layer.ita.requires_grad
    ]

    ita_param_ids = {id(param) for param in ita_params}

    other_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in ita_param_ids
    ]

    parameter_groups = [
        {
            "params": other_params,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        }
    ]

    if ita_params:
        parameter_groups.append(
            {
                "params": ita_params,
                "lr": ITA_LEARNING_RATE,
                "weight_decay": 0.0,
            }
        )

    return AdamW(parameter_groups)


def get_optimizer(model):
    parameters = get_trainable_parameters(model)

    if not parameters:
        raise RuntimeError("No trainable parameters found.")

    return AdamW(
        parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def safe_mean(values):
    return float(np.mean(values)) if values else 0.0


# ============================================================
# Candidate construction
# ============================================================

def build_candidates(task_routes, num_layers, new_adapter_id):
    """
    Construct candidates independently for each layer.

    Only adapters that actually appeared in previous task
    routes are considered old candidates.

    Candidate order:
        Empty adapter
        Previously selected adapters
        New adapter
    """

    candidates_by_layer = []

    for layer_index in range(num_layers):

        old_adapters = {
            str(route[layer_index])
            for route in task_routes.values()
            if str(route[layer_index]) != "0"
        }

        old_adapters = sorted(
            old_adapters,
            key=int
        )

        candidates = (
            ["0"]
            + old_adapters
            + [str(new_adapter_id)]
        )

        candidates_by_layer.append(candidates)

    return candidates_by_layer


def get_old_adapter_ids_by_layer(
    candidates_by_layer,
    route,
    new_adapter_id
):
    """
    Identify which selected adapters are previously learned.

    These are the only adapters that receive an SI penalty.
    """

    old_adapter_ids_by_layer = []

    for layer_index, selected_id in enumerate(route):

        selected_id = str(selected_id)

        if (
            selected_id != "0"
            and selected_id != str(new_adapter_id)
        ):
            old_adapter_ids_by_layer.append([selected_id])

        else:
            old_adapter_ids_by_layer.append([])

    return old_adapter_ids_by_layer


# ============================================================
# Model initialization
# ============================================================

def initialize_model():

    model = BertWithAdapterBank(
        model_name=MODEL_NAME,
        bottleneck_dim=BOTTLENECK_DIM,
        num_labels=NUM_LABELS
    )

    model.freeze_backbone()

    model = model.to(device)

    if num_gpus > 1:
        print(f"Using DataParallel across {num_gpus} GPUs.")
        model = nn.DataParallel(model)

    return model


# ============================================================
# Checkpoint utilities
# ============================================================

def capture_task_state(base_model, route, task_id):
    """
    Capture the complete state of the selected adapters and
    current classifier head.

    Adapter state_dicts include SI buffers, unlike a
    trainable-parameters-only checkpoint.
    """

    adapter_states = {}

    for layer_index, adapter_id in enumerate(route):

        adapter_id = str(adapter_id)

        if adapter_id == "0":
            continue

        adapter = base_model.get_adapter(
            layer_index,
            adapter_id
        )

        adapter_states[str(layer_index)] = {
            key: value.detach().cpu().clone()
            for key, value in adapter.state_dict().items()
        }

    head = base_model.classifier_heads[str(task_id)]

    head_state = {
        key: value.detach().cpu().clone()
        for key, value in head.state_dict().items()
    }

    return {
        "adapter_states": adapter_states,
        "head_state": head_state
    }


def restore_task_state(base_model, checkpoint, route, task_id):

    for layer_index, adapter_id in enumerate(route):

        adapter_id = str(adapter_id)

        if adapter_id == "0":
            continue

        layer_key = str(layer_index)

        if layer_key not in checkpoint["adapter_states"]:
            continue

        adapter = base_model.get_adapter(
            layer_index,
            adapter_id
        )

        adapter.load_state_dict(
            checkpoint["adapter_states"][layer_key]
        )

    head = base_model.classifier_heads[str(task_id)]

    head.load_state_dict(checkpoint["head_state"])


def save_task_checkpoint(
    base_model,
    path,
    route,
    task_id,
    metadata=None
):

    checkpoint = capture_task_state(
        base_model,
        route,
        task_id
    )

    checkpoint["metadata"] = metadata or {}

    torch.save(checkpoint, path)


def load_task_checkpoint(
    base_model,
    path,
    route,
    task_id
):

    checkpoint = torch.load(
        path,
        map_location="cpu"
    )

    restore_task_state(
        base_model,
        checkpoint,
        route,
        task_id
    )

    return checkpoint.get("metadata", {})


# ============================================================
# Entropy
# ============================================================

def calculate_entropy(base_model):

    entropies = []

    for weights in base_model.get_mixing_weights():

        entropy = -torch.sum(
            weights * torch.log(weights + 1e-12)
        )

        entropies.append(entropy)

    return torch.stack(entropies).sum(), entropies


def log_mixing_weights(model, epoch):
    base = get_base_model(model)

    print(f"\nMixing weights after search epoch {epoch}:")

    for layer_idx, (layer, weights) in enumerate(
        zip(base.iter_layers(), base.get_mixing_weights())
    ):
        weights = weights.detach().cpu().tolist()

        weight_info = ", ".join(
            f"Adapter {adapter_id}: {weight:.4f}"
            for adapter_id, weight in zip(
                layer.candidate_ids, weights
            )
        )

        print(f"  Layer {layer_idx:02d} | {weight_info}")


# ============================================================
# Training and evaluation
# ============================================================

criterion = nn.CrossEntropyLoss()


def collect_si_gradients(base_model, route):

    """
    Collect CE-only gradients for all trainable adapters
    selected by the current route.

    Returns:
        Dictionary:
            (layer_index, adapter_id) -> {
                parameter_name: gradient
            }
    """

    gradients_by_adapter = {}

    for layer_index, adapter_id in enumerate(route):

        adapter = base_model.get_adapter(
            layer_index,
            adapter_id
        )

        if adapter is None:
            continue

        adapter_gradients = {}

        for name, param in adapter.named_parameters():

            if not param.requires_grad:
                continue

            if param.grad is None:
                continue

            adapter_gradients[name] = param.grad.detach().clone()

        gradients_by_adapter[
            (layer_index, adapter_id)
        ] = adapter_gradients

    return gradients_by_adapter


def run_epoch(
    model,
    loader,
    optimizer=None,
    description=None,
    objective="classification",
    si_route=None,
    old_adapter_ids_by_layer=None,
    accumulate_si=False
):
    """
    Runs one training or evaluation epoch.

    objective:
        classification:
            Cross-entropy only.

        search:
            Cross-entropy + entropy regularization.

        finetuning:
            Cross-entropy + SI regularization.
    """

    training = optimizer is not None

    base_model = get_base_model(model)

    if training:

        model.train()

        # Frozen BERT backbone remains in evaluation mode.
        base_model.bert.eval()

    else:
        model.eval()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_si_loss = 0.0
    total_entropy = 0.0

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

            ce_loss = criterion(logits, labels)

            loss = ce_loss

            si_loss_value = torch.zeros(
                (),
                device=device
            )

            entropy_value = torch.zeros(
                (),
                device=device
            )

            if objective == "search":

                entropy_value, _ = calculate_entropy(
                    base_model
                )

                loss = (
                    ce_loss
                    + ENTROPY_WEIGHT * entropy_value
                )

            elif objective == "finetuning":

                if old_adapter_ids_by_layer is not None:

                    si_loss_value = base_model.si_penalty(
                        old_adapter_ids_by_layer
                    )

                    loss = (
                        ce_loss
                        + SI_LAMBDA * si_loss_value
                    )

            
            if training:

                if objective == "finetuning" and accumulate_si and si_route is not None:

                    # 1. Backpropagate CE loss alone.
                    ce_loss.backward(retain_graph=True)

                    # 2. Save unclipped CE-only gradients.
                    ce_gradients_by_adapter = collect_si_gradients(
                        base_model,
                        si_route
                    )

                    # 3. Backpropagate SI penalty separately.
                    if si_loss_value.requires_grad and SI_LAMBDA != 0:
                        (SI_LAMBDA * si_loss_value).backward()

                else:

                    # Normal training for warmup, search, and evaluation-compatible cases.
                    loss.backward()

                    # if objective == "search" and optimizer_updates == 0:

                    #     print("\nArchitecture gradient diagnostic:")

                    #     for layer_idx, layer in enumerate(base_model.iter_layers()):

                    #         if layer.ita is not None:
                    #             print(
                    #                 f"Layer {layer_idx:02d} | "
                    #                 f"ita: {layer.ita.detach().cpu().tolist()} | "
                    #                 f"gradient: "
                    #                 f"{None if layer.ita.grad is None else layer.ita.grad.detach().cpu().tolist()}"
                    #             )

                    ce_gradients_by_adapter = None

                # 4. Clip the combined gradients.
                torch.nn.utils.clip_grad_norm_(
                    [
                        param
                        for group in optimizer.param_groups
                        for param in group["params"]
                    ],
                    max_norm=GRADIENT_CLIP_NORM
                )

                # 5. Update parameters.
                optimizer.step()

                # 6. Accumulate SI using saved CE-only gradients.
                if ce_gradients_by_adapter is not None:

                    base_model.si_accumulate_step(
                        si_route,
                        ce_gradients_by_adapter
                    )

                optimizer_updates += 1


            predictions = torch.argmax(
                logits,
                dim=1
            )

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_ce_loss += ce_loss.item() * batch_size
            total_si_loss += si_loss_value.item() * batch_size
            total_entropy += entropy_value.item() * batch_size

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

    return {
        "loss": total_loss / total,
        "cross_entropy_loss": total_ce_loss / total,
        "si_loss": total_si_loss / total,
        "entropy": total_entropy / total,
        "accuracy": correct / total,
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        ),
        "optimizer_updates": optimizer_updates,
        "time_seconds": elapsed_time
    }


# ============================================================
# Route evaluation
# ============================================================

def evaluate_task(
    model,
    task_id,
    route,
    test_loader,
    description
):

    base_model = get_base_model(model)

    base_model.set_route(route)
    base_model.set_active_task(task_id)

    return run_epoch(
        model,
        test_loader,
        description=description
    )


# ============================================================
# Stage 1: Decision / architecture search
# ============================================================

def run_architecture_search(
    model,
    task_name,
    task_id,
    train_loader,
    val_loader,
    candidates_by_layer,
    new_adapter_id,
    task_checkpoint_dir
):

    print("\n" + "-" * 60)
    print("STAGE 1: ARCHITECTURE SEARCH")
    print("-" * 60)

    base_model = get_base_model(model)

    search_checkpoint_path = os.path.join(
        task_checkpoint_dir,
        "search_state.pt"
    )

    search_history = []

    base_model.set_search_candidates(
        candidates_by_layer=candidates_by_layer,
        new_adapter_id=new_adapter_id,
        logits_trainable=False,
        empty_logit=EMPTY_LOGIT,
        old_logit=OLD_LOGIT,
        new_logit=NEW_LOGIT
    )

    base_model.set_active_task(task_id)

    total_updates = 0
    cumulative_train_time = 0.0
    cumulative_epoch_wall_time = 0.0

    # --------------------------------------------------------
    # Warmup: train the new adapter and head.
    # Architecture logits remain frozen.
    # --------------------------------------------------------

    print("\n--- Warmup ---")

    base_model.set_search_logits_trainable(False)

    optimizer = get_optimizer(model)

    for epoch in range(1, WARMUP_EPOCHS + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            description=(
                f"{task_name} | Warmup {epoch}/{WARMUP_EPOCHS}"
            )
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            description=(
                f"{task_name} | Warmup Validation {epoch}"
            )
        )

        total_updates += train_metrics["optimizer_updates"]
        cumulative_train_time += train_metrics["time_seconds"]

        epoch_time = time.perf_counter() - epoch_start
        cumulative_epoch_wall_time += epoch_time

        record = {
            "stage": "warmup",
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "epoch_wall_time_seconds": epoch_time,
            "cumulative_optimizer_updates": total_updates,
            "cumulative_train_time_seconds": cumulative_train_time
        }

        search_history.append(record)

        print(
            f"Warmup {epoch} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Updates: {total_updates}"
        )

    # --------------------------------------------------------
    # Architecture search: train new adapter, head and logits.
    # --------------------------------------------------------

    print("\n--- Architecture Search ---")

    base_model.set_search_logits_trainable(True)

    # Rebuild optimizer so that it includes the now-trainable
    # architecture logits.
    optimizer = get_search_optimizer(model)

    for epoch in range(1, SEARCH_EPOCHS + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            objective="search",
            description=(
                f"{task_name} | Search {epoch}/{SEARCH_EPOCHS}"
            )
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            description=(
                f"{task_name} | Search Validation {epoch}"
            )
        )

        total_updates += train_metrics["optimizer_updates"]
        cumulative_train_time += train_metrics["time_seconds"]

        epoch_time = time.perf_counter() - epoch_start
        cumulative_epoch_wall_time += epoch_time

        weights = [
            weight.detach().cpu().tolist()
            for weight in base_model.get_mixing_weights()
        ]

        record = {
            "stage": "search",
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "mixing_weights": weights,
            "epoch_wall_time_seconds": epoch_time,
            "cumulative_optimizer_updates": total_updates,
            "cumulative_train_time_seconds": cumulative_train_time
        }

        search_history.append(record)

        print(
            f"Search {epoch} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Entropy: {train_metrics['entropy']:.4f}"
        )

        log_mixing_weights(model, epoch)


    # --------------------------------------------------------
    # Discrete route selection
    # --------------------------------------------------------

    route = base_model.select_route()
    base_model.set_search_logits_trainable(False)

    print("\nSelected route:")

    for layer_index, adapter_id in enumerate(route):
        print(
            f"Layer {layer_index:02d}: Adapter {adapter_id}"
        )

    final_weights = [
        {
            "candidate_ids": layer.candidate_ids,
            "weights": layer.get_mixing_weights()
            .detach()
            .cpu()
            .tolist()
        }
        for layer in base_model.iter_layers()
    ]

    search_time = sum(
        record["train"]["time_seconds"]
        + record["validation"]["time_seconds"]
        for record in search_history
    )

    search_summary = {
        "task": task_name,
        "candidate_ids_by_layer": candidates_by_layer,
        "selected_route": route,
        "final_mixing_weights": final_weights,
        "epochs": search_history,
        "optimizer_updates": total_updates,
        "training_only_time_seconds": cumulative_train_time,
        "epoch_wall_time_seconds": cumulative_epoch_wall_time,
        "measured_train_validation_time_seconds": search_time
    }

    torch.save(
        {
            "route": route,
            "candidate_ids_by_layer": candidates_by_layer,
            "mixing_weights": final_weights,
            "adapter_states": {
                str(layer_index): {
                    key: value.detach().cpu().clone()
                    for key, value in base_model.get_adapter(
                        layer_index,
                        new_adapter_id
                    ).state_dict().items()
                }
                for layer_index in range(base_model.num_layers)
            }
        },
        search_checkpoint_path
    )

    history_path = os.path.join(
        HISTORY_DIR,
        f"{task_name}_search_history.json"
    )

    save_json(search_summary, history_path)

    return (
        route,
        search_summary,
        search_checkpoint_path
    )


# ============================================================
# Stage 2: Fine-tuning
# ============================================================

def run_finetuning(
    model,
    task_name,
    task_id,
    route,
    new_adapter_id,
    candidates_by_layer,
    train_loader,
    val_loader,
    task_checkpoint_dir
):

    print("\n" + "-" * 60)
    print("STAGE 2: FINE-TUNING")
    print("-" * 60)

    base_model = get_base_model(model)

    base_model.configure_finetuning(
        route=route,
        active_task_id=task_id
    )

    old_adapter_ids_by_layer = get_old_adapter_ids_by_layer(
        candidates_by_layer,
        route,
        new_adapter_id
    )

    print("Old adapters receiving SI regularization:")

    for layer_index, adapter_ids in enumerate(
        old_adapter_ids_by_layer
    ):
        if adapter_ids:
            print(
                f"Layer {layer_index:02d}: {adapter_ids}"
            )

    # Start SI tracking only now, after architecture search.
    base_model.si_begin_task(route)

    optimizer = get_optimizer(model)

    best_checkpoint_path = os.path.join(
        task_checkpoint_dir,
        "best_finetuning.pt"
    )

    local_maxima_dir = os.path.join(
        task_checkpoint_dir,
        "local_maxima"
    )

    os.makedirs(local_maxima_dir, exist_ok=True)

    rolling_checkpoint_path = os.path.join(
        task_checkpoint_dir,
        "rolling_previous_epoch.pt"
    )

    best_val_accuracy = -float("inf")
    best_for_patience = -float("inf")

    epochs_without_improvement = 0

    best_epoch = None

    total_updates = 0
    best_updates = 0

    cumulative_train_time = 0.0
    cumulative_epoch_wall_time = 0.0

    best_train_time = 0.0
    best_epoch_wall_time = 0.0

    history = []
    local_maxima = []

    previous_val_accuracy = None
    previous_previous_val_accuracy = None
    previous_epoch = None

    synchronize()
    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):

        print(f"\n--- Fine-tuning Epoch {epoch}/{MAX_EPOCHS} ---")

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer=optimizer,
            objective="finetuning",
            si_route=route,
            old_adapter_ids_by_layer=old_adapter_ids_by_layer,
            accumulate_si=True,
            description=(
                f"{task_name} | Fine-tuning {epoch}"
            )
        )

        total_updates += train_metrics["optimizer_updates"]
        cumulative_train_time += train_metrics["time_seconds"]

        val_metrics = run_epoch(
            model,
            val_loader,
            description=(
                f"{task_name} | Fine-tuning Validation {epoch}"
            )
        )

        epoch_time = time.perf_counter() - epoch_start
        cumulative_epoch_wall_time += epoch_time

        val_accuracy = val_metrics["accuracy"]

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_epoch = epoch

            best_updates = total_updates
            best_train_time = cumulative_train_time
            best_epoch_wall_time = cumulative_epoch_wall_time

            save_task_checkpoint(
                base_model,
                best_checkpoint_path,
                route,
                task_id,
                metadata={
                    "task": task_name,
                    "epoch": epoch,
                    "validation_accuracy": val_accuracy
                }
            )

            print("New best fine-tuning checkpoint saved.")

        # ----------------------------------------------------
        # Local maximum detection
        # ----------------------------------------------------

        current_checkpoint_path = os.path.join(
            task_checkpoint_dir,
            "rolling_current_epoch.pt"
        )

        save_task_checkpoint(
            base_model,
            current_checkpoint_path,
            route,
            task_id,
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

        os.replace(
            current_checkpoint_path,
            rolling_checkpoint_path
        )

        previous_previous_val_accuracy = previous_val_accuracy
        previous_val_accuracy = val_accuracy
        previous_epoch = epoch

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        significant_improvement = (
            val_accuracy >= best_for_patience + MIN_DELTA
        )

        if significant_improvement:

            best_for_patience = val_accuracy
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "validation": val_metrics,
            "epoch_wall_time_seconds": epoch_time,
            "cumulative_optimizer_updates": total_updates,
            "cumulative_train_time_seconds": cumulative_train_time,
            "cumulative_epoch_wall_time_seconds": cumulative_epoch_wall_time,
            "epochs_without_significant_improvement": (
                epochs_without_improvement
            ),
            "is_new_best": epoch == best_epoch
        })

        history_path = os.path.join(
            HISTORY_DIR,
            f"{task_name}_finetuning_history.json"
        )

        save_json(history, history_path)

        print(
            f"Train | Loss: {train_metrics['loss']:.4f} | "
            f"Acc: {train_metrics['accuracy']:.4f} | "
            f"F1: {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val   | Loss: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"F1: {val_metrics['macro_f1']:.4f}"
        )

        print(
            f"SI penalty: {train_metrics['si_loss']:.6f} | "
            f"Updates: {total_updates}"
        )

        print(
            f"Train time: {train_metrics['time_seconds']:.2f}s | "
            f"Validation time: {val_metrics['time_seconds']:.2f}s | "
            f"Epoch time: {epoch_time:.2f}s"
        )

        print(
            f"Patience: {epochs_without_improvement}/{PATIENCE}"
        )

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping triggered after {epoch} epochs."
            )

            break

    synchronize()
    training_time = time.perf_counter() - training_start

    if os.path.exists(rolling_checkpoint_path):
        os.remove(rolling_checkpoint_path)

    # --------------------------------------------------------
    # Restore best checkpoint
    # --------------------------------------------------------

    print("\nRestoring best fine-tuning checkpoint...")

    best_metadata = load_task_checkpoint(
        base_model,
        best_checkpoint_path,
        route,
        task_id
    )

    # Consolidate SI using the restored best checkpoint's
    # SI buffers, rather than the final epoch's buffers.
    base_model.si_consolidate(
        route=route,
        xi=SI_XI
    )

    consolidated_checkpoint_path = os.path.join(
        task_checkpoint_dir,
        "consolidated.pt"
    )

    save_task_checkpoint(
        base_model,
        consolidated_checkpoint_path,
        route,
        task_id,
        metadata={
            "task": task_name,
            "best_epoch": best_epoch,
            "validation_accuracy": best_val_accuracy,
            "si_consolidated": True,
            "si_lambda": SI_LAMBDA,
            "si_xi": SI_XI
        }
    )

    summary = {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "best_optimizer_updates": best_updates,
        "best_train_time_seconds": best_train_time,
        "best_epoch_wall_time_seconds": best_epoch_wall_time,
        "total_optimizer_updates": total_updates,
        "epochs_completed": len(history),
        "training_time_seconds": training_time,
        "total_train_epoch_time_seconds": cumulative_train_time,
        "local_maxima": local_maxima,
        "history": history,
        "best_checkpoint": best_checkpoint_path,
        "consolidated_checkpoint": consolidated_checkpoint_path
    }

    return summary


# ============================================================
# Main continual-learning experiment
# ============================================================

def main():

    set_seed(SEED)

    print("\nInitializing persistent model...")

    synchronize()
    model_start = time.perf_counter()

    model = initialize_model()

    synchronize()
    model_initialization_time = (
        time.perf_counter() - model_start
    )

    base_model = get_base_model(model)

    total_params = sum(
        param.numel()
        for param in base_model.parameters()
    )

    print(f"Total parameters: {total_params:,}")
    print(
        f"Model initialization time: "
        f"{model_initialization_time:.2f}s"
    )

    # Task routes are the authoritative record of which
    # adapters have actually been assigned to previous tasks.
    task_routes = {}

    # Retain test loaders for all tasks so we can evaluate
    # previous tasks after every new task.
    test_loaders = {}

    # R[i][j] = accuracy on task j after learning task i.
    accuracy_matrix = []

    task_summaries = []

    overall_start = time.perf_counter()

    # ========================================================
    # Sequential task loop
    # ========================================================

    for task_index, task_name in enumerate(TASKS):

        task_id = str(task_index + 1)
        new_adapter_id = str(task_index + 1)

        print("\n\n" + "=" * 70)
        print(
            f"STARTING TASK {task_index + 1}/{len(TASKS)}: "
            f"{task_name.upper()}"
        )
        print("=" * 70)

        task_start = time.perf_counter()

        set_seed(SEED + task_index)

        task_checkpoint_dir = os.path.join(
            CHECKPOINT_DIR,
            task_name
        )

        os.makedirs(
            task_checkpoint_dir,
            exist_ok=True
        )

        # ----------------------------------------------------
        # Load data
        # ----------------------------------------------------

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

        test_loaders[task_name] = test_loader

        data_loading_time = time.perf_counter() - data_start

        # ----------------------------------------------------
        # Add current task's adapter and classifier head
        # ----------------------------------------------------

        print("\nCreating new adapter and classifier head...")

        adapter_start = time.perf_counter()

        base_model.add_adapter(new_adapter_id)
        base_model.add_task_head(task_id)

        adapter_creation_time = (
            time.perf_counter() - adapter_start
        )

        # ----------------------------------------------------
        # Build candidates
        # ----------------------------------------------------

        candidates_by_layer = build_candidates(
            task_routes=task_routes,
            num_layers=base_model.num_layers,
            new_adapter_id=new_adapter_id
        )

        print("\nCandidate adapters by layer:")

        for layer_index, candidates in enumerate(
            candidates_by_layer
        ):
            print(
                f"Layer {layer_index:02d}: {candidates}"
            )

        # ----------------------------------------------------
        # Stage 1: Architecture search
        # ----------------------------------------------------

        (
            route,
            search_summary,
            search_checkpoint_path
        ) = run_architecture_search(
            model=model,
            task_name=task_name,
            task_id=task_id,
            train_loader=train_loader,
            val_loader=val_loader,
            candidates_by_layer=candidates_by_layer,
            new_adapter_id=new_adapter_id,
            task_checkpoint_dir=task_checkpoint_dir
        )

        # Save selected route for future candidate construction.
        task_routes[task_name] = route

        # ----------------------------------------------------
        # Stage 2: Fine-tuning
        # ----------------------------------------------------

        finetuning_summary = run_finetuning(
            model=model,
            task_name=task_name,
            task_id=task_id,
            route=route,
            new_adapter_id=new_adapter_id,
            candidates_by_layer=candidates_by_layer,
            train_loader=train_loader,
            val_loader=val_loader,
            task_checkpoint_dir=task_checkpoint_dir
        )

        # ----------------------------------------------------
        # Evaluate all learned tasks
        # ----------------------------------------------------

        print("\n" + "-" * 60)
        print("CONTINUAL LEARNING EVALUATION")
        print("-" * 60)

        row = []

        evaluation_results = {}

        for previous_index in range(task_index + 1):

            previous_task_name = TASKS[previous_index]
            previous_task_id = str(previous_index + 1)

            previous_route = task_routes[previous_task_name]

            metrics = evaluate_task(
                model=model,
                task_id=previous_task_id,
                route=previous_route,
                test_loader=test_loaders[previous_task_name],
                description=(
                    f"After {task_name} | "
                    f"Test {previous_task_name}"
                )
            )

            row.append(metrics["accuracy"])

            evaluation_results[previous_task_name] = metrics

            print(
                f"{previous_task_name:20s} | "
                f"Accuracy: {metrics['accuracy']:.4f} | "
                f"Macro F1: {metrics['macro_f1']:.4f}"
            )

        # Fill unevaluated future tasks with None.
        complete_row = (
            row
            + [None] * (len(TASKS) - len(row))
        )

        accuracy_matrix.append(complete_row)

        # ----------------------------------------------------
        # Per-task timing and summary
        # ----------------------------------------------------

        task_wall_time = time.perf_counter() - task_start

        search_updates = search_summary["optimizer_updates"]
        finetuning_updates = finetuning_summary[
            "total_optimizer_updates"
        ]

        total_task_updates = (
            search_updates + finetuning_updates
        )

        search_train_time = search_summary[
            "training_only_time_seconds"
        ]

        finetuning_train_time = finetuning_summary[
            "total_train_epoch_time_seconds"
        ]

        total_train_only_time = (
            search_train_time + finetuning_train_time
        )

        search_wall_time = search_summary[
            "epoch_wall_time_seconds"
        ]

        finetuning_wall_time = finetuning_summary[
            "training_time_seconds"
        ]

        task_summary = {
            "task": task_name,
            "task_id": task_id,
            "new_adapter_id": new_adapter_id,

            "route": route,
            "candidate_ids_by_layer": candidates_by_layer,

            "data_loading_time_seconds": data_loading_time,
            "adapter_creation_time_seconds": adapter_creation_time,

            "search": {
                "optimizer_updates": search_updates,
                "training_only_time_seconds": search_train_time,
                "epoch_wall_time_seconds": search_wall_time,
                "summary_file": os.path.join(
                    HISTORY_DIR,
                    f"{task_name}_search_history.json"
                ),
                "checkpoint": search_checkpoint_path
            },

            "finetuning": {
                "best_epoch": finetuning_summary["best_epoch"],
                "best_validation_accuracy": (
                    finetuning_summary["best_validation_accuracy"]
                ),
                "best_optimizer_updates": (
                    finetuning_summary["best_optimizer_updates"]
                ),
                "best_train_time_seconds": (
                    finetuning_summary["best_train_time_seconds"]
                ),
                "total_optimizer_updates": finetuning_updates,
                "epochs_completed": finetuning_summary["epochs_completed"],
                "training_time_seconds": (
                    finetuning_summary["training_time_seconds"]
                ),
                "training_only_time_seconds": finetuning_train_time,
                "best_checkpoint": finetuning_summary["best_checkpoint"],
                "consolidated_checkpoint": (
                    finetuning_summary["consolidated_checkpoint"]
                ),
                "local_maxima": finetuning_summary["local_maxima"]
            },

            "total_optimizer_updates": total_task_updates,
            "total_train_only_time_seconds": total_train_only_time,
            "total_training_loop_wall_time_seconds": (
                search_wall_time + finetuning_wall_time
            ),

            "si_lambda": SI_LAMBDA,
            "si_xi": SI_XI,

            "evaluation_after_learning": evaluation_results,

            "task_wall_time_seconds": task_wall_time
        }

        task_summaries.append(task_summary)

        save_json(
            task_summary,
            os.path.join(
                RESULTS_DIR,
                f"{task_name}_summary.json"
            )
        )

        # Persist the matrix after every task.
        save_json(
            {
                "tasks": TASKS,
                "accuracy_matrix": accuracy_matrix
            },
            os.path.join(
                RESULTS_DIR,
                "accuracy_matrix.json"
            )
        )

        # ----------------------------------------------------
        # Restore current task route after evaluating old tasks
        # ----------------------------------------------------

        base_model.set_route(route)
        base_model.set_active_task(task_id)

        print("\n" + "=" * 60)
        print(f"{task_name.upper()} COMPLETE")
        print("=" * 60)

        print(f"Search updates:          {search_updates}")
        print(f"Fine-tuning updates:     {finetuning_updates}")
        print(f"Total updates:           {total_task_updates}")

        print(f"Search train time:       {search_train_time:.2f}s")
        print(f"Fine-tuning train time:  {finetuning_train_time:.2f}s")
        print(f"Total train-only time:   {total_train_only_time:.2f}s")

        print(f"Task wall time:          {task_wall_time:.2f}s")

    # ========================================================
    # Final continual-learning metrics
    # ========================================================

    synchronize()
    overall_time = time.perf_counter() - overall_start

    print("\n\n" + "=" * 70)
    print("FINAL CONTINUAL LEARNING RESULTS")
    print("=" * 70)

    # --------------------------------------------------------
    # Average Score
    # --------------------------------------------------------

    final_row = accuracy_matrix[-1]

    final_accuracies = [
        value
        for value in final_row
        if value is not None
    ]

    average_score = float(np.mean(final_accuracies))

    # --------------------------------------------------------
    # Backward Transfer
    # --------------------------------------------------------

    backward_transfer_values = []

    for task_index in range(len(TASKS) - 1):

        accuracy_after_learning = accuracy_matrix[
            task_index
        ][task_index]

        final_accuracy = accuracy_matrix[
            len(TASKS) - 1
        ][task_index]

        backward_transfer_values.append(
            final_accuracy - accuracy_after_learning
        )

    backward_transfer = float(
        np.mean(backward_transfer_values)
    )

    # --------------------------------------------------------
    # Other final metrics
    # --------------------------------------------------------

    final_macro_f1_values = [
        task_summaries[-1]["evaluation_after_learning"][task]["macro_f1"]
        for task in TASKS
    ]

    average_final_macro_f1 = float(
        np.mean(final_macro_f1_values)
    )

    total_search_updates = sum(
        summary["search"]["optimizer_updates"]
        for summary in task_summaries
    )

    total_finetuning_updates = sum(
        summary["finetuning"]["total_optimizer_updates"]
        for summary in task_summaries
    )

    total_updates = (
        total_search_updates + total_finetuning_updates
    )

    total_search_train_time = sum(
        summary["search"]["training_only_time_seconds"]
        for summary in task_summaries
    )

    total_finetuning_train_time = sum(
        summary["finetuning"]["training_only_time_seconds"]
        for summary in task_summaries
    )

    total_train_only_time = (
        total_search_train_time + total_finetuning_train_time
    )

    total_training_loop_wall_time = sum(
        summary["total_training_loop_wall_time_seconds"]
        for summary in task_summaries
    )

    # --------------------------------------------------------
    # Save final results
    # --------------------------------------------------------

    final_results = {
        "experiment": EXPERIMENT_NAME,
        "tasks": TASKS,

        "accuracy_matrix": accuracy_matrix,

        "average_score": average_score,
        "average_final_macro_f1": average_final_macro_f1,

        "backward_transfer": backward_transfer,
        "backward_transfer_per_task": {
            TASKS[index]: backward_transfer_values[index]
            for index in range(len(backward_transfer_values))
        },

        "total_search_optimizer_updates": total_search_updates,
        "total_finetuning_optimizer_updates": total_finetuning_updates,
        "total_optimizer_updates": total_updates,

        "total_search_train_time_seconds": total_search_train_time,
        "total_finetuning_train_time_seconds": total_finetuning_train_time,
        "total_train_only_time_seconds": total_train_only_time,

        "total_training_loop_wall_time_seconds": (
            total_training_loop_wall_time
        ),

        "model_initialization_time_seconds": model_initialization_time,
        "overall_experiment_time_seconds": overall_time,

        "si_lambda": SI_LAMBDA,
        "si_xi": SI_XI,

        "task_summaries": task_summaries
    }

    summary_json_path = os.path.join(
        RESULTS_DIR,
        "all_safm_results.json"
    )

    save_json(
        final_results,
        summary_json_path
    )

    # --------------------------------------------------------
    # CSV: per-task summary
    # --------------------------------------------------------

    summary_csv_path = os.path.join(
        RESULTS_DIR,
        "all_safm_results.csv"
    )

    csv_fields = [
        "task",
        "best_epoch",
        "best_validation_accuracy",

        "search_optimizer_updates",
        "finetuning_optimizer_updates",
        "total_optimizer_updates",

        "search_train_time_seconds",
        "finetuning_train_time_seconds",
        "total_train_only_time_seconds",

        "total_training_loop_wall_time_seconds",
        "task_wall_time_seconds"
    ]

    with open(summary_csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=csv_fields
        )

        writer.writeheader()

        for summary in task_summaries:

            writer.writerow({
                "task": summary["task"],

                "best_epoch": summary["finetuning"]["best_epoch"],
                "best_validation_accuracy": (
                    summary["finetuning"]["best_validation_accuracy"]
                ),

                "search_optimizer_updates": (
                    summary["search"]["optimizer_updates"]
                ),

                "finetuning_optimizer_updates": (
                    summary["finetuning"]["total_optimizer_updates"]
                ),

                "total_optimizer_updates": (
                    summary["total_optimizer_updates"]
                ),

                "search_train_time_seconds": (
                    summary["search"]["training_only_time_seconds"]
                ),

                "finetuning_train_time_seconds": (
                    summary["finetuning"]["training_only_time_seconds"]
                ),

                "total_train_only_time_seconds": (
                    summary["total_train_only_time_seconds"]
                ),

                "total_training_loop_wall_time_seconds": (
                    summary["total_training_loop_wall_time_seconds"]
                ),

                "task_wall_time_seconds": (
                    summary["task_wall_time_seconds"]
                )
            })

    # --------------------------------------------------------
    # CSV: accuracy matrix
    # --------------------------------------------------------

    matrix_csv_path = os.path.join(
        RESULTS_DIR,
        "accuracy_matrix.csv"
    )

    with open(matrix_csv_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(
            ["After Task"] + list(TASKS)
        )

        for index, row in enumerate(accuracy_matrix):

            writer.writerow(
                [TASKS[index]] + row
            )

    # --------------------------------------------------------
    # Display final results
    # --------------------------------------------------------

    print("\nAccuracy matrix:")

    print("After task".ljust(22), end="")

    for task in TASKS:
        print(task[:12].rjust(14), end="")

    print()

    for index, row in enumerate(accuracy_matrix):

        print(TASKS[index].ljust(22), end="")

        for value in row:

            if value is None:
                print("-".rjust(14), end="")
            else:
                print(f"{value:.4f}".rjust(14), end="")

        print()

    print("\n" + "-" * 60)
    print("CONTINUAL LEARNING METRICS")
    print("-" * 60)

    print(f"Average Score:          {average_score:.4f}")
    print(f"Average Final Macro F1: {average_final_macro_f1:.4f}")
    print(f"Backward Transfer:     {backward_transfer:+.4f}")

    print("\nBackward Transfer per previous task:")

    for task, value in zip(
        TASKS[:-1],
        backward_transfer_values
    ):
        print(f"{task:20s}: {value:+.4f}")

    print("\n" + "-" * 60)
    print("COMPUTATIONAL COST")
    print("-" * 60)

    print(f"Search updates:             {total_search_updates}")
    print(f"Fine-tuning updates:        {total_finetuning_updates}")
    print(f"Total optimizer updates:    {total_updates}")

    print(f"Search train-only time:     {total_search_train_time:.2f}s")
    print(f"Fine-tuning train time:     {total_finetuning_train_time:.2f}s")
    print(f"Total train-only time:      {total_train_only_time:.2f}s")

    print(
        f"Training-loop wall time:    "
        f"{total_training_loop_wall_time:.2f}s"
    )

    print(f"Overall experiment time:    {overall_time:.2f}s")

    print("\nResults saved to:", RESULTS_DIR)
    print("Summary JSON:", summary_json_path)
    print("Summary CSV:", summary_csv_path)
    print("Accuracy matrix CSV:", matrix_csv_path)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
