"""Usage:  python run.py --method naive --dev
          python run.py --method joint --order 2
"""
import argparse, json, os, random
import numpy as np, torch
from avalanche.evaluation.metrics import accuracy_metrics, forgetting_metrics, bwt_metrics
from avalanche.logging import InteractiveLogger, CSVLogger
from avalanche.training.plugins import EvaluationPlugin

from config import Config, NUM_CLASSES
from data import build_benchmark
from models import AdapterBert
from strategies import REGISTRY, build_strategy


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=list(REGISTRY), default=cfg.method)
    p.add_argument("--order", type=int, default=cfg.order)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--seed", type=int, default=cfg.seed)
    for k, v in vars(p.parse_args()).items():
        setattr(cfg, k, v)

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(cfg.out_dir, f"{cfg.method}_order{cfg.order}{'_dev' if cfg.dev else ''}")
    os.makedirs(run_dir, exist_ok=True)

    bench = build_benchmark(cfg)
    model = AdapterBert(cfg.model_name, NUM_CLASSES, cfg.bottleneck)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = model.to("cuda:0")
        model = torch.nn.DataParallel(model)
    else:
        print("Using one GPU")
    evaluator = EvaluationPlugin(
        accuracy_metrics(experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        bwt_metrics(experience=True, stream=True),
        loggers=[InteractiveLogger(), CSVLogger(log_folder=run_dir)])
    strategy = build_strategy(cfg, model, evaluator, device)

    results = []
    if cfg.method == "joint":
        strategy.train(bench.train_stream, eval_streams=[])
        results.append(strategy.eval(bench.test_stream))
    else:
        for exp in bench.train_stream:
            strategy.train(exp)
            results.append(strategy.eval(bench.test_stream))  # accuracy on all tasks (seen + unseen)

    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"config": vars(cfg), "eval_after_each_task": results}, f, indent=1, default=float)
    final = results[-1]
    print("\nFinal stream accuracy:", {k: round(v, 4) for k, v in final.items() if "Acc_Stream" in k})


if __name__ == "__main__":
    main()
