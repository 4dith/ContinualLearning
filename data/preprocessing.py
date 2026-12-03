
import os

import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk


# --------------------------------------------------
# Tokenization
# --------------------------------------------------

def tokenize_dataset(dataset, tokenizer, max_length=128):
    """
    Tokenize a Hugging Face Dataset.

    Expected input columns:
        text
        label

    Returns a tokenized Hugging Face Dataset containing:
        input_ids
        attention_mask
        labels
    """

    def tokenize_batch(batch):
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length
        )

        # Preserve the labels in the tokenized dataset.
        encoded["labels"] = batch["label"]

        return encoded

    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )

    return tokenized


# --------------------------------------------------
# Save tokenized datasets
# --------------------------------------------------

def save_tokenized_dataset(
    dataset,
    tokenizer,
    output_dir,
    max_length=128
):
    """
    Tokenize all three splits of a task and save them to disk.

    Expected dataset structure:
        {
            "train": Dataset,
            "validation": Dataset,
            "test": Dataset
        }
    """

    os.makedirs(output_dir, exist_ok=True)

    for split_name, split_dataset in dataset.items():

        print(f"\nTokenizing {split_name}...")

        tokenized = tokenize_dataset(
            split_dataset,
            tokenizer,
            max_length
        )

        split_dir = os.path.join(output_dir, split_name)

        tokenized.save_to_disk(split_dir)

        print(
            f"Saved {split_name}: {len(tokenized)} examples"
        )


# --------------------------------------------------
# Load tokenized datasets
# --------------------------------------------------

def load_tokenized_dataset(task_name, data_dir):
    """
    Load previously tokenized splits from disk.

    Expected directory structure:
        data_dir/
            task_name/
                train/
                validation/
                test/
    """

    task_dir = os.path.join(data_dir, task_name)

    datasets = {}

    for split_name in ["train", "validation", "test"]:

        split_dir = os.path.join(task_dir, split_name)

        print(f"Loading {task_name}/{split_name}...")

        dataset = load_from_disk(split_dir)

        # Convert the required columns to PyTorch tensors.
        dataset.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"]
        )

        datasets[split_name] = dataset

    return datasets


# --------------------------------------------------
# Create DataLoaders from tokenized datasets
# --------------------------------------------------

def create_dataloaders_from_tokenized(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size=16,
    num_workers=0
):
    """
    Create PyTorch DataLoaders from already-tokenized datasets.
    No tokenization or downloading occurs here.
    """

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return {
        "train": train_loader,
        "validation": val_loader,
        "test": test_loader
    }
