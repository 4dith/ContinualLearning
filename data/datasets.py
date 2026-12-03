from datasets import load_dataset, Value
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Dataset configurations
# --------------------------------------------------

DATASET_CONFIGS = {
    "imdb": {
        "path": "stanfordnlp/imdb",
        "config": None,
        "text_column": "text",
        "label_column": "label"
    },

    "sst2": {
        "path": "nyu-mll/glue",
        "config": "sst2",
        "text_column": "sentence",
        "label_column": "label"
    },

    "yelp": {
        "path": "fancyzhx/yelp_polarity",
        "config": None,
        "text_column": "text",
        "label_column": "label"
    },

    "amazon": {
        "path": "fancyzhx/amazon_polarity",
        "config": None,
        "text_column": "content",
        "label_column": "label"
    },

    "rotten_tomatoes": {
        "path": "cornell-movie-review-data/rotten_tomatoes",
        "config": None,
        "text_column": "text",
        "label_column": "label"
    }
}


# --------------------------------------------------
# Loading and standardization
# --------------------------------------------------

def load_raw_dataset(task_name):
    """
    Download a dataset from Hugging Face.

    Standardizes its columns to:
        text
        label
    """

    config = DATASET_CONFIGS[task_name]

    if config["config"] is None:
        dataset = load_dataset(config["path"])
    else:
        dataset = load_dataset(
            config["path"],
            config["config"]
        )

    text_column = config["text_column"]
    label_column = config["label_column"]

    standardized = {}

    for split_name, split in dataset.items():

        # Retain only the relevant columns.
        split = split.select_columns([
            text_column,
            label_column
        ])

        # Standardize column names.
        if text_column != "text":
            split = split.rename_column(text_column, "text")

        if label_column != "label":
            split = split.rename_column(label_column, "label")

        standardized[split_name] = split

    return standardized


# --------------------------------------------------
# Label normalization
# --------------------------------------------------

def normalize_labels(dataset_splits):
    """
    Convert binary labels to:
        0 = negative
        1 = positive

    The smaller original label becomes 0,
    and the larger original label becomes 1.
    """

    train_labels = sorted(
        set(dataset_splits["train"]["label"])
    )

    if len(train_labels) != 2:
        raise ValueError(
            f"Expected two training labels, got {train_labels}"
        )

    label_mapping = {
        train_labels[0]: 0,
        train_labels[1]: 1
    }

    normalized = {}

    for split_name, split in dataset_splits.items():
        split = split.cast_column("label", Value("int64"))

        def map_labels(batch):
            return {
                "label": [
                    label_mapping.get(label, -1)
                    for label in batch["label"]
                ]
            }

        normalized[split_name] = split.map(
            map_labels,
            batched=True,
            desc=f"Normalizing labels: {split_name}"
        )

    return normalized


# --------------------------------------------------
# Stratified sampling
# --------------------------------------------------

def stratified_sample(dataset, sample_size, seed=42):
    """
    Select a stratified subset of a dataset.

    The class proportions are preserved.
    """

    if sample_size > len(dataset):
        raise ValueError(
            f"Requested {sample_size} examples, "
            f"but only {len(dataset)} are available."
        )

    if sample_size == len(dataset):
        return dataset.shuffle(seed=seed)

    indices = list(range(len(dataset)))
    labels = dataset["label"]

    selected_indices, _ = train_test_split(
        indices,
        train_size=sample_size,
        stratify=labels,
        random_state=seed
    )

    return dataset.select(selected_indices)


def stratified_train_val_split(
    dataset,
    val_size=500,
    seed=42
):
    """
    Split a dataset into disjoint training and validation pools.
    """

    indices = list(range(len(dataset)))
    labels = dataset["label"]

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_size,
        stratify=labels,
        random_state=seed
    )

    return (
        dataset.select(train_indices),
        dataset.select(val_indices)
    )


# --------------------------------------------------
# Dataset preparation
# --------------------------------------------------

def prepare_task_data(
    task_name,
    train_size=3000,
    val_size=500,
    test_size=500,
    seed=42
):
    """
    Load and prepare one task.

    Returns:
        {
            "train": Dataset,
            "validation": Dataset,
            "test": Dataset
        }
    """

    print(f"\nPreparing task: {task_name}")

    splits = load_raw_dataset(task_name)

    splits = normalize_labels(splits)

    train_source = splits["train"]

    # Find a labeled official test split.
    test_source = splits.get("test")

    if test_source is not None:
        if not set(test_source["label"]).issubset({0, 1}):
            test_source = None

    # If the official test split has no labels,
    # use the official validation split as test.
    if test_source is None:
        test_source = splits.get("validation")

        if test_source is None:
            raise ValueError(
                f"No labeled test split available for {task_name}"
            )

        validation_source = None

    else:
        validation_source = splits.get("validation")

        # Check that the validation split is labeled.
        if validation_source is not None:
            if not set(validation_source["label"]).issubset({0, 1}):
                validation_source = None

    # If no suitable validation split exists,
    # carve validation examples out of training data.
    if validation_source is None:

        train_pool, validation_source = stratified_train_val_split(
            train_source,
            val_size=val_size,
            seed=seed
        )

    else:
        train_pool = train_source

    # Select balanced subsets.
    train_dataset = stratified_sample(
        train_pool,
        train_size,
        seed
    )

    val_dataset = stratified_sample(
        validation_source,
        min(val_size, len(validation_source)),
        seed + 1
    )

    test_dataset = stratified_sample(
        test_source,
        min(test_size, len(test_source)),
        seed + 2
    )

    print(
        f"Train: {len(train_dataset)} | "
        f"Validation: {len(val_dataset)} | "
        f"Test: {len(test_dataset)}"
    )

    return {
        "train": train_dataset,
        "validation": val_dataset,
        "test": test_dataset
    }

