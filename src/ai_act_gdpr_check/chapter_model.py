"""Small PyTorch classifier: which chapter of the AI Act or GDPR does a passage belong to?

A side experiment, not part of the assistant. It shows the full model lifecycle on the
1,078 chunks that `aicheck parse` writes: training in PyTorch on the CPU, tracking runs and
registering the model with MLflow, exporting to ONNX and checking that ONNX Runtime gives the
same answers, faster.

The model is deliberately small (bag of word stems, mean of embeddings, one linear layer), so
it trains in seconds on a laptop and every step stays easy to explain.

Train/test split: by article or annex, never by paragraph, so paragraphs of one article do not
end up on both sides (that would inflate the score).

Needs the optional dependencies: pip install -e ".[ml]"
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .bm25 import term_id, tokens

BUCKETS = 2**15  # hashed vocabulary; id 0 is padding
MAX_LEN = 256


@dataclass
class Config:
    dim: int = 64
    epochs: int = 40
    batch_size: int = 32
    lr: float = 0.01
    weight_decay: float = 1e-5
    dropout: float = 0.2
    seed: int = 7
    test_share: int = 5  # one group in five goes to the test set


# ---------- data ----------

def load_rows(data_dir: Path) -> list[dict]:
    rows = []
    for name in ("ai_act", "gdpr"):
        path = data_dir / "processed" / f"{name}.jsonl"
        with path.open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def label_of(row: dict) -> str:
    """ai_act:III for an article in Chapter III, ai_act:annexes for an annex point."""
    if row["kind"] == "annex":
        return f"{row['law']}:annexes"
    return f"{row['law']}:{row['chapter'].split(':')[0].replace('Chapter', '').strip()}"


def group_of(row: dict) -> str:
    return f"{row['law']}:{row['kind']}:{row['number']}"


def split(rows: list[dict], share: int) -> tuple[list[dict], list[dict]]:
    """Deterministic split by article/annex: the same group always lands on the same side."""
    train, test = [], []
    for row in rows:
        (test if zlib.crc32(group_of(row).encode()) % share == 0 else train).append(row)
    return train, test


def encode(text: str, max_len: int = MAX_LEN) -> list[int]:
    ids = [term_id(t) % (BUCKETS - 1) + 1 for t in tokens(text)][:max_len]
    return ids + [0] * (max_len - len(ids))


# ---------- metrics (plain Python, no extra dependency) ----------

def scores(gold: list[str], pred: list[str], labels: list[str]) -> dict:
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    f1s = []
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        if tp + fn == 0:  # class absent from the test set
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"accuracy": round(acc, 3), "macro_f1": round(sum(f1s) / len(f1s), 3)}


# ---------- model ----------

def build_model(n_labels: int, cfg: Config):
    import torch
    from torch import nn

    class ChapterClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(BUCKETS, cfg.dim, padding_idx=0)
            self.drop = nn.Dropout(cfg.dropout)
            self.out = nn.Linear(cfg.dim, n_labels)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            mask = (ids != 0).unsqueeze(-1).float()
            summed = (self.emb(ids) * mask).sum(dim=1)
            mean = summed / mask.sum(dim=1).clamp(min=1.0)
            return self.out(self.drop(mean))

    return ChapterClassifier()


def train(train_x, train_y, n_labels: int, cfg: Config, log=None):
    import torch

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    model = build_model(n_labels, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()
    x, y = torch.tensor(train_x), torch.tensor(train_y)
    order = list(range(len(x)))
    for epoch in range(cfg.epochs):
        model.train()
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if log:
            log(epoch, total / len(order))
    model.eval()
    return model


def predict_torch(model, x) -> list[int]:
    import torch

    with torch.no_grad():
        return model(torch.tensor(x)).argmax(dim=1).tolist()


# ---------- ONNX ----------

def export_onnx(model, path: Path) -> None:
    import torch

    example = torch.zeros((1, MAX_LEN), dtype=torch.long)
    torch.onnx.export(model, (example,), str(path), input_names=["ids"], output_names=["logits"],
                      dynamic_axes={"ids": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)


def onnx_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def parity(model, session, x) -> dict:
    """Do PyTorch and ONNX Runtime give the same logits and the same answers?"""
    import numpy as np
    import torch

    with torch.no_grad():
        ref = model(torch.tensor(x)).numpy()
    got = session.run(["logits"], {"ids": np.array(x, dtype=np.int64)})[0]
    return {"max_abs_diff": float(abs(ref - got).max()),
            "same_answers": int((ref.argmax(1) == got.argmax(1)).sum()), "n": len(x)}


def benchmark(model, session, x, repeats: int = 200) -> dict:
    """Median latency of one passage, model call only (tokenising is the same for both)."""
    import numpy as np
    import torch

    torch.set_num_threads(1)  # same thread count as the ONNX session: a fair comparison
    one_t = torch.tensor(x[:1])
    one_n = np.array(x[:1], dtype=np.int64)

    def median_ms(fn) -> float:
        for _ in range(20):
            fn()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000)
        return round(statistics.median(times), 4)

    with torch.no_grad():
        t_ms = median_ms(lambda: model(one_t))
    o_ms = median_ms(lambda: session.run(["logits"], {"ids": one_n}))
    return {"torch_ms": t_ms, "onnx_ms": o_ms, "speedup": round(t_ms / o_ms, 2)}


# ---------- run ----------

def run(data_dir: Path, out_dir: Path, cfg: Config, tracking_uri: str, register: bool = True) -> dict:
    # No usage data leaves the machine.
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    import mlflow
    import torch

    torch.set_num_threads(2)
    rows = load_rows(data_dir)
    train_rows, test_rows = split(rows, cfg.test_share)
    labels = sorted({label_of(r) for r in rows})
    index = {lab: i for i, lab in enumerate(labels)}
    train_x = [encode(r["text"]) for r in train_rows]
    test_x = [encode(r["text"]) for r in test_rows]
    train_y = [index[label_of(r)] for r in train_rows]
    gold = [label_of(r) for r in test_rows]

    majority = Counter(label_of(r) for r in train_rows).most_common(1)[0][0]
    baseline = scores(gold, [majority] * len(gold), labels)

    out_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("chapter-classifier")
    with mlflow.start_run() as active:
        mlflow.log_params({**asdict(cfg), "buckets": BUCKETS, "max_len": MAX_LEN, "labels": len(labels),
                           "train_rows": len(train_rows), "test_rows": len(test_rows),
                           "torch": torch.__version__})
        t0 = time.perf_counter()
        model = train(train_x, train_y, len(labels), cfg,
                      log=lambda e, loss: mlflow.log_metric("train_loss", loss, step=e))
        seconds = round(time.perf_counter() - t0, 1)
        pred = [labels[i] for i in predict_torch(model, test_x)]
        result = scores(gold, pred, labels)
        mlflow.log_metrics({"test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"],
                            "baseline_accuracy": baseline["accuracy"], "train_seconds": seconds})

        onnx_path = out_dir / "chapter_classifier.onnx"
        export_onnx(model, onnx_path)
        session = onnx_session(onnx_path)
        same = parity(model, session, test_x)
        speed = benchmark(model, session, test_x)
        mlflow.log_metrics({"onnx_max_abs_diff": same["max_abs_diff"], "torch_ms": speed["torch_ms"],
                            "onnx_ms": speed["onnx_ms"]})
        (out_dir / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
        mlflow.log_artifact(str(onnx_path))
        mlflow.log_artifact(str(out_dir / "labels.json"))
        model_uri = None
        if register:
            import onnx

            info = mlflow.onnx.log_model(onnx.load(str(onnx_path)), name="model",
                                         registered_model_name="chapter-classifier")
            model_uri = info.model_uri
        report = {"run_id": active.info.run_id, "labels": len(labels), "train_rows": len(train_rows),
                  "test_rows": len(test_rows), "train_seconds": seconds, "test": result,
                  "majority_baseline": baseline, "onnx_parity": same, "latency": speed,
                  "model_uri": model_uri}
    (out_dir / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data", help="folder with processed/ai_act.jsonl and gdpr.jsonl")
    ap.add_argument("--out", default="out/chapter_model")
    ap.add_argument("--tracking-uri", default="sqlite:///out/mlflow.db")
    ap.add_argument("--epochs", type=int, default=Config.epochs)
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args(argv)
    cfg = Config(epochs=args.epochs)
    report = run(Path(args.data), Path(args.out), cfg, args.tracking_uri, register=not args.no_register)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
