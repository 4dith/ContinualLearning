"""Frozen BERT + one shared set of bottleneck adapters + one classification head."""
import torch.nn as nn
from transformers import BertModel


class Adapter(nn.Module):
    def __init__(self, dim=768, bottleneck=64):
        super().__init__()
        self.down, self.up = nn.Linear(dim, bottleneck), nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)  # starts as identity

    def forward(self, x):
        return x + self.up(torch_relu(self.down(x)))


torch_relu = nn.functional.relu


class LayerWithAdapter(nn.Module):
    """Wraps a BERT layer and applies an adapter to its output."""
    def __init__(self, layer, adapter):
        super().__init__()
        self.layer, self.adapter = layer, adapter

    def forward(self, *args, **kwargs):
        out = self.layer(*args, **kwargs)
        if isinstance(out, tuple):
            return (self.adapter(out[0]),) + out[1:]
        return self.adapter(out)


class AdapterBert(nn.Module):
    """Input x: LongTensor [B, 2, L] = (input_ids, attention_mask)."""
    def __init__(self, model_name, num_classes, bottleneck=64):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        for p in self.bert.parameters():
            p.requires_grad = False
        dim = self.bert.config.hidden_size
        for i, layer in enumerate(self.bert.encoder.layer):
            self.bert.encoder.layer[i] = LayerWithAdapter(layer, Adapter(dim, bottleneck))
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.bert.eval()  # no dropout inside the frozen backbone (adapters have none)
        return self

    def forward(self, x):
        x = x.long()
        out = self.bert(input_ids=x[:, 0], attention_mask=x[:, 1])
        return self.classifier(self.dropout(out.pooler_output))

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
