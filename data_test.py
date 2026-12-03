from transformers import GPT2Tokenizer

from data.datasets import prepare_all_tasks


# Load GPT-2 tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# GPT-2 has no dedicated padding token.
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"


# Prepare all five tasks
datasets = prepare_all_tasks(
    tokenizer=tokenizer,
    train_size=3000,
    val_size=500,
    test_size=500,
    batch_size=16,
    max_length=128,
    seed=42
)

for task_name, loaders in datasets.items():

    print(f"\n{'=' * 40}")
    print(task_name.upper())
    print(f"{'=' * 40}")

    for split_name, loader in loaders.items():

        batch = next(iter(loader))

        print(f"\n{split_name}:")
        print("Number of batches:", len(loader))
        print("Input IDs:", batch["input_ids"].shape)
        print("Attention mask:", batch["attention_mask"].shape)
        print("Labels:", batch["labels"].shape)

        print("Labels in batch:", batch["labels"].tolist())