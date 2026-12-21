"""Baseline 3: fine-tune a small transformer on the weak labels, then predict the gold set.

Standalone on purpose (needs only pandas, numpy, torch, transformers), so it runs the
same way on a laptop CPU, a GitHub Actions runner, or a free Kaggle / Colab GPU with just
two files uploaded:

    python scripts/train_transformer.py \\
        --train data/processed/train_weak.parquet \\
        --gold labels/gold_sample.csv \\
        --out results/distilbert/model_output.csv

then score it from the repo:

    python -m maude_signal.eval score distilbert results/distilbert/model_output.csv

Training data: a class- and group-balanced sample of the weak-label train part
(`--per-class`), dev = the last train months (weak labels) for picking the best epoch.
Texts are cut to the first `--max-len` tokens (event text first, then the manufacturer
narrative). The gold labels are never read here.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd


def balanced(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    cap = max(1, per_class // df["group"].nunique())
    parts = [
        g.sample(min(len(g), cap), random_state=seed)
        for _, g in df.groupby(["weak_label", "group"])
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def macro_f1(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    f1s = []
    for c in np.unique(y):
        tp = ((y == c) & (p == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / max((y == c).sum(), 1)
        f1s.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def gold_text(df: pd.DataFrame) -> list[str]:
    out = []
    for e, m in zip(df["event_text"], df["mfr_text"], strict=True):
        parts = [str(x).strip() for x in (e, m) if isinstance(x, str) and x.strip()]
        out.append("\n\n".join(parts))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--train", type=Path, default=Path("data/processed/train_weak.parquet"))
    p.add_argument("--gold", type=Path, default=Path("labels/gold_sample.csv"))
    p.add_argument("--out", type=Path, default=Path("results/distilbert/model_output.csv"))
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--per-class", type=int, default=1500)
    p.add_argument("--dev-per-class", type=int, default=300)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    a = p.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_parquet(a.train)
    tr = balanced(df[df["part"] == "train"], a.per_class, a.seed)
    dev = balanced(df[df["part"] == "dev"], a.dev_per_class, a.seed)
    classes = sorted(df["weak_label"].unique())
    cid = {c: i for i, c in enumerate(classes)}
    print(f"device {device}; train {len(tr):,}, dev {len(dev):,}; {len(classes)} classes")

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=cid
    ).to(device)

    def batches(texts, labels=None, shuffle=False):
        idx = list(range(len(texts)))
        loader = DataLoader(idx, batch_size=a.batch if labels is not None else 64, shuffle=shuffle)
        for b in loader:
            enc = tok(
                [texts[i] for i in b],
                truncation=True,
                max_length=a.max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            if labels is not None:
                enc["labels"] = torch.tensor([labels[i] for i in b], device=device)
            yield enc

    @torch.no_grad()
    def predict(texts):
        model.eval()
        probs = []
        for enc in batches(texts):
            probs.append(torch.softmax(model(**enc).logits, -1).cpu().numpy())
        return np.concatenate(probs)

    # Class weights: the balanced sample still has fewer rows for rare classes.
    counts = tr["weak_label"].map(cid).value_counts().reindex(range(len(classes)), fill_value=1)
    weights = torch.tensor((len(tr) / (len(classes) * counts)).to_numpy(), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    texts, labels = list(tr["text"]), list(tr["weak_label"].map(cid))
    best, best_state, log = -1.0, None, []
    t0 = time.perf_counter()
    for ep in range(a.epochs):
        model.train()
        for i, enc in enumerate(batches(texts, labels, shuffle=True)):
            y = enc.pop("labels")
            loss = loss_fn(model(**enc).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            if i % 100 == 0:
                elapsed = time.perf_counter() - t0
                print(f"epoch {ep + 1} step {i}: loss {loss.item():.3f} ({elapsed:.0f}s)")
        dp = predict(list(dev["text"])).argmax(1)
        f1 = macro_f1(dev["weak_label"], [classes[i] for i in dp])
        log.append({"epoch": ep + 1, "dev_macro_f1_vs_weak": f1})
        print(f"epoch {ep + 1}: dev macro-F1 vs weak labels {f1:.3f}")
        if f1 > best:
            best = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)

    gold = pd.read_csv(a.gold, dtype={"mdr_report_key": str})
    t1 = time.perf_counter()
    gp = predict(gold_text(gold))
    pred_s = time.perf_counter() - t1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "mdr_report_key": gold["mdr_report_key"],
            "label": [classes[i] for i in gp.argmax(1)],
            "confidence": gp.max(1).round(4),
        }
    ).to_csv(a.out, index=False)
    run = {
        "model": a.model,
        "device": device,
        "train_rows": len(tr),
        "max_len": a.max_len,
        "epochs": a.epochs,
        "lr": a.lr,
        "batch": a.batch,
        "train_seconds": train_s,
        "predict_seconds": pred_s,
        "epochs_log": log,
        "dev_macro_f1_vs_weak": best,
    }
    a.out.with_suffix(".json").write_text(json.dumps(run, indent=1) + "\n")
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
