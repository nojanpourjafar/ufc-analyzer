"""Model comparison on 2025 only. The separate 2024 calibration year stays out."""

from importlib import import_module
from pathlib import Path

import numpy as np

from .inplay import beta, metrics
from .inplay_history import dataset
from .inplay_training import save
from .model import _sigmoid

TREES = {"xgboost": "XGBClassifier", "lightgbm": "LGBMClassifier", "catboost": "CatBoostClassifier"}


def bayes(x, y, test, strength=10):
    """Beta-binomial estimate by 50-point Elo bin and signed round margin.

    Canonicalize to the corner with the higher rating, breaking ties by
    margin. The prior mean is the pre-fight Elo probability. Counts are
    observation-weighted, so do not interpret them as independent trials.
    """

    def cell(row):
        gap, margin = row[0], row[-2]
        reverse = gap < 0 or (gap == 0 and margin < 0)
        return (int(abs(gap) // 50), int(np.sign(-margin if reverse else margin))), reverse

    cells = {}
    for row, result in zip(x, y):
        key, reverse = cell(row)
        wins, n = cells.get(key, (0.0, 0))
        cells[key] = (wins + (1 - result if reverse else result), n + 1)
    forecasts = []
    for row in test:
        key, reverse = cell(row)
        wins, n = cells.get(key, (0.0, 0))
        prior = _sigmoid(abs(row[0]) * np.log(10) / 400)
        p = (strength * prior + wins) / (strength + n)
        if row[0] == 0 and row[-2] == 0:
            p = 0.5
        forecasts.append(1 - p if reverse else p)
    return np.array(forecasts)


def prefixes(frame, scale):
    """Build a causal sequence per row, with padding strictly after the score index."""
    sequences = np.zeros((len(frame), 4, len(scale)), dtype=np.float32)
    seen = {}
    for i, r in enumerate(frame.itertuples(index=False)):
        key = (r.date, r.event, r.a, r.b)
        prefix = seen.setdefault(key, [])
        if r.n != len(prefix) + 1 or r.n > 4:
            raise ValueError("missing or duplicate round in benchmark")
        prefix.append(r.x / scale)
        sequences[i, : r.n] = prefix
    return sequences


def temporal(torch, train, validation):
    """Single-layer unidirectional GRU, scored at each observed prefix."""
    scale = np.sqrt(np.mean(np.stack(train.x) ** 2, axis=0))
    scale[scale == 0] = 1

    def tensors(frame):
        return torch.from_numpy(prefixes(frame, scale)), torch.tensor(
            frame.n.to_numpy() - 1, dtype=torch.long
        )

    x, ends = tensors(train)
    v, last = tensors(validation)
    target = torch.tensor(train.y.to_numpy(), dtype=torch.float32)
    torch.manual_seed(7)
    rnn = torch.nn.GRU(len(scale), 16, batch_first=True)
    head = torch.nn.Linear(16, 1, bias=False)
    opt = torch.optim.Adam([*rnn.parameters(), *head.parameters()], lr=0.005, weight_decay=0.0001)

    def logits(batch, index):
        outputs, _ = rnn(torch.cat([batch, -batch]))
        a, b = outputs.chunk(2)
        return head((a - b)[torch.arange(len(batch)), index] * 0.5).flatten()

    for _ in range(12):
        for group in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits(x[group], ends[group]), target[group]
            )
            loss.backward()
            opt.step()
    with torch.no_grad():
        return logits(v, last).sigmoid().numpy()


def boosted(module, name, x, y, v):
    params = {
        "catboost": {
            "iterations": 100,
            "depth": 4,
            "thread_count": 2,
            "verbose": False,
            "allow_writing_files": False,
        },
        "xgboost": {"n_estimators": 100, "max_depth": 4, "n_jobs": 2},
        "lightgbm": {"n_estimators": 100, "max_depth": 4, "n_jobs": 2, "verbosity": -1},
    }
    model = getattr(module, TREES[name])(**params[name], random_state=7, learning_rate=0.05)
    model.fit(np.vstack([x, -x]), np.r_[y, 1 - y])
    return (model.predict_proba(v)[:, 1] + 1 - model.predict_proba(-v)[:, 1]) / 2


def benchmark():
    data = dataset()
    train = data[data.date < "2024"]
    validation = data[data.date.str.startswith("2025")]
    x = np.stack(train.x)
    y = train.y.to_numpy()
    v = np.stack(validation.x)
    truth = validation.y.to_numpy()
    forecasts = {"ridge": _sigmoid(v @ beta(x, y, 5)), "bayes": bayes(x, y, v)}
    unavailable = {}
    versions = {}
    for name in ("torch", *TREES):
        try:
            module = import_module(name)
        except (ImportError, OSError) as exc:
            unavailable[name] = type(exc).__name__
            continue
        versions[name] = module.__version__
        if name == "torch":
            threads = module.get_num_threads()
            try:
                module.set_num_threads(2)
                with module.random.fork_rng(devices=[]):
                    forecasts["gru"] = temporal(module, train, validation)
            finally:
                module.set_num_threads(threads)
        else:
            forecasts[name] = boosted(module, name, x, y, v)
    report = {
        "training_before": "2024",
        "validation": "2025",
        "training_fights": int((train.n == 1).sum()),
        "training_rows": len(train),
        "validation_fights": int((validation.n == 1).sum()),
        "validation_rows": len(validation),
        "models": {key: metrics(truth, p) for key, p in forecasts.items()},
        "unavailable": unavailable,
        "versions": versions,
    }
    save(Path("benchmark_report.json"), report)
    for key, m in report["models"].items():
        print(key, m["accuracy"], m["brier"], m["loss"])
    print("Unavailable:", unavailable)
    return report


if __name__ == "__main__":
    benchmark()
