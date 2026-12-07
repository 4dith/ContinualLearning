"""All settings in one place. Override the main ones from the command line (see run.py)."""
from dataclasses import dataclass

# HF dataset id, text fields (concatenated), label column, label offset in the
# shared 33-class space. Yelp and Amazon share the same 5 sentiment labels (4-8),
# which is why the benchmark has 4 + 5 + 14 + 10 = 33 classes (Zhang et al. 2015,
# as used by MbPA / LAMOL). Verify the HF ids below if a download fails.
TASKS = {
    "ag_news": dict(path="fancyzhx/ag_news",   fields=["text"], label="label", offset=0),
    "yelp":    dict(path="Yelp/yelp_review_full", fields=["text"], label="label", offset=4),
    "amazon":  dict(path="SetFit/amazon_reviews_multi_en", fields=["text"], label="label", offset=4),
    "dbpedia": dict(path="fancyzhx/dbpedia_14", fields=["title", "content"], label="label", offset=9),
    "yahoo":   dict(path="community-datasets/yahoo_answers_topics",
                    fields=["question_title", "question_content", "best_answer"], label="topic", offset=23),
}
NUM_CLASSES = 33

# The four standard task orders from the benchmark (written from memory: double-check).
ORDERS = {
    1: ["yelp", "ag_news", "dbpedia", "amazon", "yahoo"],
    2: ["dbpedia", "yahoo", "ag_news", "amazon", "yelp"],
    3: ["yelp", "yahoo", "amazon", "dbpedia", "ag_news"],
    4: ["ag_news", "yelp", "amazon", "yahoo", "dbpedia"],
}


@dataclass
class Config:
    method: str = "naive"          # naive | ewc | si | joint  (see strategies.py)
    order: int = 1
    dev: bool = False              # small development subsets
    seed: int = 42
    model_name: str = "bert-base-uncased"
    bottleneck: int = 64
    max_len: int = 512
    batch_size: int = 32
    epochs: int = 1
    lr: float = 1e-4
    weight_decay: float = 0.01
    ewc_lambda: float = 1000.0
    si_lambda: float = 1.0
    data_cache: str = "./data_cache"
    out_dir: str = "./results"

    @property
    def n_train(self): return 2000 if self.dev else 115_000
    @property
    def n_test(self): return 500 if self.dev else 7_600
