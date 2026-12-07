
"""Analyze BERT token lengths across the five continual-learning datasets.

Uses the same text construction, tokenizer, dataset order, shuffle seed,
and sampling procedure as the benchmark loader.

No truncation is applied during measurement.
"""

import argparse
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from config import TASKS, ORDERS


CANDIDATE_LENGTHS = [64, 96, 128, 160, 192, 256, 320, 384, 448, 512]


def get_texts(batch, fields):
    """Reproduce the benchmark's text construction exactly."""
    return [
        " ".join(s or "" for s in parts)
        for parts in zip(*[batch[f] for f in fields])
    ]


def analyze_split(dataset, fields, tokenizer, batch_size):
    """Return actual token lengths without truncation."""
    lengths = []

    for start in range(0, len(dataset), batch_size):
        batch = dataset[start:start + batch_size]
        texts = get_texts(batch, fields)

        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )

        lengths.extend(len(ids) for ids in encoded["input_ids"])

    return np.asarray(lengths)


def print_statistics(name, split, lengths):
    print(f"\n{'=' * 75}")
    print(f"{name.upper()} | {split.upper()}")
    print(f"{'=' * 75}")

    print(f"Samples: {len(lengths)}")
    print(f"Mean:    {np.mean(lengths):.2f}")
    print(f"Median:  {np.median(lengths):.2f}")
    print(f"Std:     {np.std(lengths):.2f}")
    print(f"Min:     {np.min(lengths)}")
    print(f"Max:     {np.max(lengths)}")

    print("\nPercentiles:")
    for p in [50, 75, 90, 95, 97, 98, 99, 99.5, 100]:
        print(f"  P{p:<5}: {np.percentile(lengths, p):.1f}")

    print("\nTruncation analysis:")
    print(f"{'Max Length':<15}{'Truncated':<15}{'Coverage':<15}")

    for max_len in CANDIDATE_LENGTHS:
        truncated = np.sum(lengths > max_len)
        coverage = 100 * (1 - truncated / len(lengths))

        print(
            f"{max_len:<15}"
            f"{truncated:<15}"
            f"{coverage:.2f}%"
        )


def recommend_length(all_lengths, target_coverage):
    """Smallest candidate length meeting the target coverage."""
    for max_len in CANDIDATE_LENGTHS:
        coverage = np.mean(all_lengths <= max_len) * 100

        if coverage >= target_coverage:
            return max_len, coverage

    return None, None


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=256)

    # 0 means use the complete split.
    parser.add_argument("--n-train", type=int, default=0)
    parser.add_argument("--n-test", type=int, default=0)

    parser.add_argument(
        "--model-name",
        type=str,
        default="bert-base-uncased",
    )

    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    task_order = ORDERS[args.order]

    print("\nTOKEN LENGTH ANALYSIS")
    print(f"Model: {args.model_name}")
    print(f"Task order: {task_order}")
    print(f"Seed: {args.seed}")
    print(f"Batch size: {args.batch_size}")
    print(f"Train samples: {args.n_train or 'ALL'}")
    print(f"Test samples: {args.n_test or 'ALL'}")

    combined = {
        "train": [],
        "test": [],
    }

    for name in task_order:
        cfg = TASKS[name]
        raw = load_dataset(cfg["path"])

        for split, n in [
            ("train", args.n_train),
            ("test", args.n_test),
        ]:
            ds = raw[split].shuffle(seed=args.seed)

            if n > 0:
                ds = ds.select(range(min(n, len(ds))))

            lengths = analyze_split(
                ds,
                cfg["fields"],
                tokenizer,
                args.batch_size,
            )

            print_statistics(name, split, lengths)
            combined[split].append(lengths)

    # Aggregate statistics across all five datasets.
    for split in ["train", "test"]:
        all_lengths = np.concatenate(combined[split])

        print_statistics("ALL DATASETS", split, all_lengths)

        print(f"\nRECOMMENDATIONS ({split.upper()})")
        for target in [90, 95, 97, 98, 99]:
            length, coverage = recommend_length(
                all_lengths,
                target,
            )

            if length is None:
                print(
                    f"  {target}% coverage: "
                    "Not achievable with candidates up to 512"
                )
            else:
                print(
                    f"  {target}% coverage: "
                    f"max_length={length} "
                    f"(actual coverage={coverage:.2f}%)"
                )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
