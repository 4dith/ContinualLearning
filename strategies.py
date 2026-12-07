"""Baseline registry. To add a method: write a function and decorate it with @register("name")."""
import torch
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from avalanche.training.supervised import Naive, EWC, SynapticIntelligence, JointTraining

REGISTRY = {}


def register(name):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


@register("naive")   # lower bound: plain sequential fine-tuning
def naive(model, cfg, **kw):
    return Naive(model=model, **kw)


@register("ewc")     # 'online' keeps a single penalty -> avoids storing a BERT copy per task
def ewc(model, cfg, **kw):
    return EWC(model=model, ewc_lambda=cfg.ewc_lambda, mode="online", decay_factor=0.9, **kw)


@register("si")
def si(model, cfg, **kw):
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    return SynapticIntelligence(model=model, si_lambda=cfg.si_lambda, excluded_parameters=frozen, **kw)


@register("joint")   # multi-task upper bound: trains on all tasks' data at once
def joint(model, cfg, **kw):
    return JointTraining(model=model, **kw)


def build_strategy(cfg, model, evaluator, device):
    base_model = model.module if isinstance(model, torch.nn.DataParallel) else model

    optimizer = AdamW(
        base_model.trainable_parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    return REGISTRY[cfg.method](
        model=model, cfg=cfg, optimizer=optimizer, criterion=CrossEntropyLoss(),
        train_mb_size=cfg.batch_size, eval_mb_size=cfg.batch_size * 2,
        train_epochs=cfg.epochs, device=device, evaluator=evaluator)
