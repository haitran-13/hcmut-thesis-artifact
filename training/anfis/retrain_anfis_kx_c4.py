#!/usr/bin/env python3
"""Train ANFIS v4 as a per-step continuous risk quantifier.

Inputs:  kl_latest  -- KL divergence at current step      (range [0, 1])
         x3_std     -- sliding-window std of pixel-diff   (range [0, 0.15])
Output:  risk in [0, 1] via sigmoid(anfis_raw_output)

Ground-truth risk surface:
  alpha = clip(kl / 0.8 + x3_std / 0.05, 0.0, 1.0)

x3_std captures motion dynamics: smooth arm yields constant x3_raw (low std),
jerky/vibration yields fluctuating x3_raw (high std).

Training objective: MSE in logit-space to avoid gradient vanishing at
boundaries 0 and 1.  Mathematically equivalent target:
  y_logit = logit(clip(alpha, 0.01, 0.99))
  loss = MSE(anfis_raw_output, y_logit)

Stratified sampling: 50% uniform over full range, 50% in low-risk
sub-region [0,0.4]x[0,0.025] to ensure the low-risk corner is covered.

Run from the repository root:
  python3 training/anfis/retrain_anfis_kx_c4.py --K 10 --X 0.124703 --out <file>.pt

C4 rerun copy (scripts/retrain_anfis_kx_c4.py) of rssm/retrain_transit_anfis_synthetic.py. Added only --K, --X,
--out (target alpha = clip(kl/K + x3_std/X, 0, 1); paper K = 0.8, X = 0.05). The sampling domain, the low-risk
sub-region, the initial rule centres and the spot-check points are scaled by K/0.8 on the kl axis and by X/0.05 on
the x3_std axis, so the problem is the paper's one in units of (kl/K, x3_std/X); with --K 0.8 --X 0.05 the script
is the original. --out must not exist (no overwrite):
  python3 scripts/retrain_anfis_kx_c4.py --K 3.14333 --X 0.124703 --out models/anfis/dev/anfis_k3.14_x0.125.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ANFIS risk-mapper (Sugeno, Gaussian MFs), inlined to keep this script
# self-contained. Identical to the class camera_detect.py uses to load v4.
class ANFIS(nn.Module):
    def __init__(self, n_features: int = 5, n_rules: int = 8):
        super().__init__()
        self.n_features = n_features
        self.n_rules = n_rules
        self.centers = nn.Parameter(torch.randn(n_rules, n_features))
        self.log_widths = nn.Parameter(torch.zeros(n_rules, n_features))
        self.consequents = nn.Parameter(torch.zeros(n_rules, n_features + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        widths = torch.exp(self.log_widths).clamp(min=1e-3)
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)
        mu = torch.exp(-0.5 * (diff / widths.unsqueeze(0)).pow(2))
        w = mu.prod(dim=-1)
        w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
        x_aug = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], dim=-1)
        f = (x_aug.unsqueeze(1) * self.consequents.unsqueeze(0)).sum(dim=-1)
        return (w_norm * f).sum(dim=-1)

REPO = Path(__file__).parent.parent.parent
OUTPUT_PATH = REPO / "Code/models/anfis/anfis_transit_v4.pt"  # replaced by --out in main()
KL_K, X3_X = 0.8, 0.05  # replaced by --K, --X in main() (not "X": main() uses X for the dataset)
SK, SX = 1.0, 1.0  # domain scale: K / 0.8, X / 0.05

N_FEATURES = 2   # [kl_latest, x3_std]
N_RULES = 6
N_SAMPLES = 10_000
SEED = 42
EPOCHS = 5000
LR = 5e-3


def risk(kl: np.ndarray, x3_std: np.ndarray) -> np.ndarray:
    return np.clip(kl / KL_K + x3_std / X3_X, 0.0, 1.0).astype(np.float32)


def generate_dataset(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = N_SAMPLES // 2

    # Half: uniform over full domain
    kl_u = rng.uniform(0.0, 1.0 * SK, half).astype(np.float32)
    x3_u = rng.uniform(0.0, 0.15 * SX, half).astype(np.float32)

    # Half: focused in low-risk sub-region [0, 0.4] x [0, 0.025]
    kl_l = rng.uniform(0.0, 0.4 * SK, N_SAMPLES - half).astype(np.float32)
    x3_l = rng.uniform(0.0, 0.025 * SX, N_SAMPLES - half).astype(np.float32)

    kl_all = np.concatenate([kl_u, kl_l])
    x3_all = np.concatenate([x3_u, x3_l])
    X = np.stack([kl_all, x3_all], axis=1)
    y = risk(kl_all, x3_all)
    return X, y


def train(X_tr: np.ndarray, y_tr: np.ndarray,
          X_val: np.ndarray, y_val: np.ndarray) -> ANFIS:
    torch.manual_seed(SEED)
    model = ANFIS(n_features=N_FEATURES, n_rules=N_RULES)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    Xtr = torch.from_numpy(X_tr)
    Xva = torch.from_numpy(X_val)

    # Train in logit-space: avoids gradient vanishing near 0/1 boundaries.
    # logit(clamp(y, 0.01, 0.99)) gives finite targets for all y in [0,1].
    y_tr_logit = torch.logit(torch.from_numpy(y_tr).clamp(0.01, 0.99))
    y_va_logit = torch.logit(torch.from_numpy(y_val).clamp(0.01, 0.99))
    yva_prob = torch.from_numpy(y_val)

    # Init rule centers spread across the 2D input domain [kl, x3_std].
    # x3_std domain: [0, 0.15]; normalization denominator = 0.05.
    with torch.no_grad():
        centers_init = np.array([
            [0.02, 0.002],  # very low risk (nominal smooth motion)
            [0.15, 0.008],  # low risk
            [0.35, 0.020],  # moderate risk (Medium/High boundary)
            [0.55, 0.035],  # high risk (High zone)
            [0.80, 0.05],   # very high risk (Critical zone)
            [0.80, 0.12],   # saturated corner
        ], dtype=np.float32) * np.array([SK, SX], dtype=np.float32)
        model.centers.data = torch.from_numpy(centers_init)

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        raw = model(Xtr)
        loss = nn.functional.mse_loss(raw, y_tr_logit)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (epoch + 1) % 1000 == 0:
            model.eval()
            with torch.no_grad():
                raw_val = model(Xva)
                logit_mse = nn.functional.mse_loss(raw_val, y_va_logit).item()
                prob_mse = nn.functional.mse_loss(
                    torch.sigmoid(raw_val), yva_prob
                ).item()
            print(
                f"  epoch {epoch+1}/{EPOCHS}"
                f"  logit_mse={logit_mse:.5f}"
                f"  prob_mse={prob_mse:.6f}",
                flush=True,
            )

    return model


def main() -> None:
    global KL_K, X3_X, SK, SX, OUTPUT_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=float, default=0.8)
    ap.add_argument("--X", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    KL_K, X3_X, SK, SX, OUTPUT_PATH = a.K, a.X, a.K / 0.8, a.X / 0.05, a.out
    if OUTPUT_PATH.exists():
        raise SystemExit(f"refusing to overwrite {OUTPUT_PATH}")
    print("[Retrain v4] Generating synthetic dataset ...", flush=True)
    X, y = generate_dataset()
    print(
        f"  samples={N_SAMPLES} (50% full-range + 50% low-risk sub-region [0,0.4]x[0,0.025])",
        flush=True,
    )
    print(
        f"  target: min={y.min():.3f}  mean={y.mean():.3f}  max={y.max():.3f}"
        f"  pct_saturated={100*(y >= 0.999).mean():.1f}%",
        flush=True,
    )

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(N_SAMPLES)
    split = int(0.8 * N_SAMPLES)
    X_tr, y_tr = X[idx[:split]], y[idx[:split]]
    X_val, y_val = X[idx[split:]], y[idx[split:]]
    print(f"  train={len(X_tr)}  val={len(X_val)}", flush=True)

    print("\n[Retrain v4] Training ANFIS (logit-space MSE) ...", flush=True)
    model = train(X_tr, y_tr, X_val, y_val)

    model.eval()
    with torch.no_grad():
        Xva_t = torch.from_numpy(X_val)
        yva_t = torch.from_numpy(y_val)
        Xtr_t = torch.from_numpy(X_tr)
        ytr_t = torch.from_numpy(y_tr)
        val_mse = nn.functional.mse_loss(
            torch.sigmoid(model(Xva_t)), yva_t
        ).item()
        train_mse = nn.functional.mse_loss(
            torch.sigmoid(model(Xtr_t)), ytr_t
        ).item()

    print(
        f"\n[Retrain v4] Final: train_mse={train_mse:.6f}  val_mse={val_mse:.6f}",
        flush=True,
    )

    # Spot-check: [kl, x3_std] -> expected alpha = clip(kl/0.8 + x3_std/0.05, 0, 1)
    # Semantic zones: Safe<0.2, Medium 0.2-0.5, High 0.5-0.8, Critical>=0.8
    spot = np.array([
        [0.00, 0.000],  # expected 0.000 (Safe)
        [0.08, 0.005],  # expected 0.200 (nominal: kl=0.08/0.8=0.10 + std=0.005/0.05=0.10)
        [0.32, 0.010],  # expected 0.600 (High zone)
        [0.40, 0.020],  # expected 0.900 (Critical)
        [0.40, 0.040],  # expected 1.000 (clipped)
        [0.80, 0.050],  # expected 1.000 (clipped)
        [0.16, 0.004],  # expected 0.280 (Medium)
    ], dtype=np.float32) * np.array([SK, SX], dtype=np.float32)
    expected = risk(spot[:, 0], spot[:, 1])
    with torch.no_grad():
        predicted = torch.sigmoid(model(torch.from_numpy(spot))).numpy()

    print("\n[Retrain v4] Spot-check:", flush=True)
    print(
        "  kl      x3_std   expected  predicted  err",
        flush=True,
    )
    for i in range(len(spot)):
        err = abs(predicted[i] - expected[i])
        print(
            f"  {spot[i,0]:>6.3f}  {spot[i,1]:>7.3f}  {expected[i]:>8.3f}  {predicted[i]:>9.3f}  {err:>6.4f}",
            flush=True,
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "anfis_state_dict": model.state_dict(),
        "anfis_config": {"n_features": N_FEATURES, "n_rules": N_RULES},
        "feature_names": ["kl_latest", "x3_std"],
        "source": "synthetic_regression_v4",
        "target_fn": f"clip(kl/{KL_K} + x3_std/{X3_X}, 0.0, 1.0)",
        "inference": "alpha = sigmoid(anfis_raw_output)",
    }, OUTPUT_PATH)
    print(f"\n[Retrain v4] Saved: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
