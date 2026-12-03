import os
from config import *
from transformers import AutoTokenizer
from data.datasets import prepare_task_data
from data.preprocessing import save_tokenized_dataset


# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# --------------------------------------------------
# Prepare and tokenize datasets
# --------------------------------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

for task_index, task_name in enumerate(TASKS):

    print("\n" + "=" * 50)
    print(f"Processing task: {task_name}")
    print("=" * 50)

    # Download and sample the raw dataset.
    task_data = prepare_task_data(
        task_name=task_name,
        train_size=TRAIN_SIZE,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
        seed=SEED + task_index
    )

    # Tokenize and save all three splits.
    task_output_dir = os.path.join(
        OUTPUT_DIR,
        task_name
    )

    save_tokenized_dataset(
        dataset=task_data,
        tokenizer=tokenizer,
        output_dir=task_output_dir,
        max_length=MAX_LENGTH
    )

    print(f"\nFinished processing {task_name}!")


print("\n" + "=" * 50)
print("ALL DATASETS PROCESSED SUCCESSFULLY!")
print("=" * 50)
