
import csv
import numpy as np
from transformers import AutoTokenizer

from config import MODEL_NAME, TASKS, SEED
from data.datasets import prepare_task_data


# --------------------------------------------------
# Analysis Configuration
# --------------------------------------------------

TRAIN_SIZE = 5000
VAL_SIZE = 750
TEST_SIZE = 750

BATCH_SIZE = 128
LENGTH_LIMITS = [128, 256, 384, 512]

OUTPUT_CSV = "token_length_analysis.csv"


# --------------------------------------------------
# Initialize
# --------------------------------------------------

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

all_results = []


# --------------------------------------------------
# Token Length Analysis
# --------------------------------------------------

def analyze_split(dataset, task_name, split_name):

    lengths = []

    texts = dataset["text"]

    for start in range(0, len(texts), BATCH_SIZE):

        batch_texts = texts[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch_texts,
            truncation=False,
            padding=False,
            add_special_tokens=True
        )

        batch_lengths = [
            len(input_ids)
            for input_ids in encoded["input_ids"]
        ]

        lengths.extend(batch_lengths)

    lengths = np.array(lengths)

    print(f"\n{task_name.upper()} - {split_name.upper()}")
    print("-" * 55)

    print(f"Examples: {len(lengths)}")
    print(f"Mean length: {np.mean(lengths):.2f}")
    print(f"Median length: {np.median(lengths):.2f}")
    print(f"90th percentile: {np.percentile(lengths, 90):.2f}")
    print(f"95th percentile: {np.percentile(lengths, 95):.2f}")
    print(f"99th percentile: {np.percentile(lengths, 99):.2f}")
    print(f"Maximum length: {np.max(lengths)}")

    for limit in LENGTH_LIMITS:

        truncated = np.sum(lengths > limit)
        percentage = (truncated / len(lengths)) * 100

        print(
            f"Exceeding {limit:3d} tokens: "
            f"{truncated:5d} "
            f"({percentage:6.2f}%)"
        )

        all_results.append({
            "task": task_name,
            "split": split_name,
            "limit": limit,
            "examples": len(lengths),
            "exceeding_limit": int(truncated),
            "percentage_truncated": round(percentage, 2),
            "mean_length": round(float(np.mean(lengths)), 2),
            "median_length": round(float(np.median(lengths)), 2),
            "p90": round(float(np.percentile(lengths, 90)), 2),
            "p95": round(float(np.percentile(lengths, 95)), 2),
            "p99": round(float(np.percentile(lengths, 99)), 2),
            "maximum": int(np.max(lengths))
        })


# --------------------------------------------------
# Process All Tasks
# --------------------------------------------------

for task_index, task_name in enumerate(TASKS):

    print("\n" + "=" * 65)
    print(f"ANALYZING: {task_name.upper()}")
    print("=" * 65)

    task_data = prepare_task_data(
        task_name=task_name,
        train_size=TRAIN_SIZE,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
        seed=SEED + task_index
    )

    for split_name in ["train", "validation", "test"]:

        analyze_split(
            dataset=task_data[split_name],
            task_name=task_name,
            split_name=split_name
        )


# --------------------------------------------------
# Save Results
# --------------------------------------------------

fieldnames = list(all_results[0].keys())

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(all_results)

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print(f"Results saved to: {OUTPUT_CSV}")
print("=" * 65)
