"""
Train the seal classifier MLP on captured NDJSON samples.

Pipeline (mirrors plan.md §Phase 4):
    1. Load NDJSON samples produced by the /capture screen.
    2. Build 106-dim feature vectors (extract_features.py — MUST match features.ts).
    3. Leave-one-subject-out CV: reports generalization honestly.
    4. Train final model on all subjects.
    5. Temperature-scale the softmax on a held-out val split (Guo et al. 2017).
    6. Export weights as JSON for the in-app JSI forward pass.
    7. Write metrics report: confusion matrix, per-class P/R/F1, ECE.

Requires: numpy, scikit-learn, torch. No GPU needed; trains in <1 min on CPU.

Usage:
    python ml/train.py --input samples.ndjson --out src/game/weights/model.v1.json

Gate for shipping (plan.md §5.5): LOSO macro-F1 ≥ 0.90. If below, inspect
the confusion matrix and iterate on features — do not ship.
"""

from __future__ import annotations
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("pip install torch numpy scikit-learn", file=sys.stderr)
    raise

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import FEATURE_DIM, build_features, hand_from_sample_entry  # noqa: E402

LABELS: List[str] = [
    "rat", "ox", "tiger", "hare", "dragon", "snake",
    "horse", "ram", "monkey", "bird", "dog", "boar", "clap", "none",
]
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

HIDDEN = [128, 64]


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], out_dim: int, dropout: float = 0.3):
        super().__init__()
        layers: List[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers += [nn.Linear(prev, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_samples(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, y, subjects = [], [], []
    with path.open() as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"skip line {line_no}: {e}", file=sys.stderr)
                continue
            if rec.get("v") != 1:
                continue
            label = rec["label"]
            if label not in LABEL_TO_IDX:
                continue
            hands = [hand_from_sample_entry(h) for h in rec.get("hands", [])]
            # build_features returns float64 to match TS runtime precision;
            # cast to float32 here for compact on-disk storage and torch.
            vec = build_features(hands).astype(np.float32)
            X.append(vec)
            y.append(LABEL_TO_IDX[label])
            subjects.append(rec.get("subject", "unknown"))
    return np.stack(X), np.array(y, dtype=np.int64), np.array(subjects)


def train_one(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    epochs: int = 50, lr: float = 1e-3, batch: int = 128, seed: int = 0,
) -> MLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(FEATURE_DIM, HIDDEN, NUM_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    X_tr_t = torch.from_numpy(X_tr).float()
    y_tr_t = torch.from_numpy(y_tr).long()
    X_va_t = torch.from_numpy(X_va).float()
    y_va_t = torch.from_numpy(y_va).long()

    n = len(X_tr)
    best_val = math.inf
    best_state = None
    patience, bad = 8, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            logits = model(X_tr_t[idx])
            loss = F.cross_entropy(logits, y_tr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(X_va_t)
            val_loss = F.cross_entropy(val_logits, y_va_t).item()
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def fit_temperature(model: MLP, X_va: np.ndarray, y_va: np.ndarray) -> float:
    """Single-parameter temperature scaling (Guo et al., ICML 2017)."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_va).float())
    labels = torch.from_numpy(y_va).long()
    T = torch.nn.Parameter(torch.ones(1) * 1.0)
    opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / T, labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(T.item())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float32)
    edges = np.linspace(0, 1, bins + 1)
    ece_val = 0.0
    N = len(y)
    for i in range(bins):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.sum() == 0:
            continue
        ece_val += (mask.sum() / N) * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece_val)


def loso_evaluate(X: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> Dict:
    """Leave-one-subject-out cross-validation."""
    unique = np.unique(subjects)
    if len(unique) < 2:
        print("Only one subject — LOSO skipped. "
              "Results will overestimate generalization.", file=sys.stderr)
        return {"skipped": True}
    logo = LeaveOneGroupOut()
    per_subject = {}
    for train_idx, test_idx in logo.split(X, y, groups=subjects):
        subj = str(subjects[test_idx[0]])
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        X_tr_in, X_val, y_tr_in, y_val = train_test_split(
            X_tr, y_tr, test_size=0.15, random_state=0, stratify=y_tr
        )
        model = train_one(X_tr_in, y_tr_in, X_val, y_val)
        model.eval()
        with torch.no_grad():
            probs = F.softmax(model(torch.from_numpy(X_te).float()), dim=1).numpy()
        pred = probs.argmax(axis=1)
        p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
        per_subject[subj] = {
            "precision": float(p), "recall": float(r), "f1": float(f1),
            "n": int(len(y_te)),
        }
    macro_f1 = float(np.mean([v["f1"] for v in per_subject.values()]))
    return {"per_subject": per_subject, "macro_f1": macro_f1}


def export_weights(model: MLP, temperature: float, out_path: Path) -> None:
    """Serialize weights in the format consumed by src/game/classifier.ts."""
    layers = []
    for lyr in model.net:
        if isinstance(lyr, nn.Linear):
            layers.append({
                "W": lyr.weight.detach().cpu().tolist(),  # [out, in]
                "b": lyr.bias.detach().cpu().tolist(),    # [out]
            })
    payload = {
        "version": 1,
        "input_dim": FEATURE_DIM,
        "hidden_dims": HIDDEN,
        "output_dim": NUM_CLASSES,
        "labels": LABELS,
        "temperature": temperature,
        "layers": layers,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True, help="NDJSON samples")
    ap.add_argument("--out", type=Path, required=True, help="output weights JSON")
    ap.add_argument("--report", type=Path, default=None, help="metrics report JSON")
    args = ap.parse_args()

    X, y, subjects = load_samples(args.input)
    if len(X) == 0:
        print("no samples", file=sys.stderr)
        sys.exit(1)
    print(f"loaded {len(X)} samples, {len(np.unique(subjects))} subjects, "
          f"{len(np.unique(y))}/{NUM_CLASSES} classes")

    # --- LOSO report (honest generalization) ---
    loso = loso_evaluate(X, y, subjects)
    if "macro_f1" in loso:
        print(f"LOSO macro-F1: {loso['macro_f1']:.3f}")

    # --- final model on all data with held-out val for temperature + ECE ---
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.15, random_state=0, stratify=y
    )
    model = train_one(X_tr, y_tr, X_va, y_va)
    T = fit_temperature(model, X_va, y_va)

    model.eval()
    with torch.no_grad():
        logits_va = model(torch.from_numpy(X_va).float())
        probs_va = F.softmax(logits_va / T, dim=1).numpy()
    pred_va = probs_va.argmax(axis=1)
    cm = confusion_matrix(y_va, pred_va, labels=list(range(NUM_CLASSES))).tolist()
    clf_report = classification_report(
        y_va, pred_va, target_names=LABELS, output_dict=True, zero_division=0
    )
    ece_val = ece(probs_va, y_va)
    print(f"temperature: {T:.3f}   ECE (val): {ece_val:.3f}")

    export_weights(model, T, args.out)
    print(f"wrote weights → {args.out}")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "n_samples": int(len(X)),
            "n_subjects": int(len(np.unique(subjects))),
            "loso": loso,
            "val_confusion_matrix": cm,
            "val_classification_report": clf_report,
            "val_ece": ece_val,
            "temperature": T,
            "labels": LABELS,
        }, indent=2))
        print(f"wrote report → {args.report}")


if __name__ == "__main__":
    main()
