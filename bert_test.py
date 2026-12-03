
import torch
import torch.nn as nn
import copy

from transformers import (
    AutoTokenizer,
    BertForSequenceClassification
)

from models import BertWithAdapters


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# --------------------------------------------------
# 1. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)


# --------------------------------------------------
# 2. Load baseline BERT classification model
# --------------------------------------------------

baseline_model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
).to(device)

baseline_model.eval()


# --------------------------------------------------
# 3. Create our modified model
# --------------------------------------------------

# Copy the exact BERT backbone weights.
bert_copy = copy.deepcopy(baseline_model.bert)

model = BertWithAdapters(
    bottleneck_dim=64,
    num_labels=2,
    bert_model=bert_copy
).to(device)

# Copy the exact classification head weights.
model.classifier.load_state_dict(
    baseline_model.classifier.state_dict()
)

model.eval()


# --------------------------------------------------
# 4. Prepare a batch of two examples
# --------------------------------------------------

texts = [
    "This movie was absolutely fantastic!",
    "The film was boring and disappointing."
]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
).to(device)


# --------------------------------------------------
# 5. Compare outputs
# --------------------------------------------------

with torch.no_grad():

    baseline_logits = baseline_model(**inputs).logits

    modified_logits = model(**inputs)


# --------------------------------------------------
# 6. Verify output dimensions
# --------------------------------------------------

print("\nBaseline logits shape:", baseline_logits.shape)
print("Modified logits shape:", modified_logits.shape)

assert modified_logits.shape == (2, 2), (
    "Expected two logits per example!"
)

print("\nTwo logits per example: PASS")


# --------------------------------------------------
# 7. Verify identical initial outputs
# --------------------------------------------------

max_difference = (
    baseline_logits - modified_logits
).abs().max().item()

identical = torch.allclose(
    baseline_logits,
    modified_logits,
    atol=1e-6,
    rtol=1e-5
)

print("\nMaximum difference:", max_difference)
print("Identical:", identical)

assert identical, (
    "Modified model does not reproduce baseline outputs!"
)

print("\nInitial equivalence test: PASS")
