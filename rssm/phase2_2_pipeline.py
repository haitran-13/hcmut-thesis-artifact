#!/usr/bin/env python3
"""Camera45 RSSM training utilities (active pipeline).

This module is intentionally compact and keeps only the pieces currently needed:
  - reusable utility functions used by tests and training scripts
  - a phase-embedding training entrypoint for camera45 normal data
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from components import RSSMModel


@dataclass
class SequenceSample:
    split: str
    episode: str
    label: int
    frames: list[Path]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    rank_sum_pos = 0.0
    idx = 0
    while idx < len(pairs):
        j = idx + 1
        while j < len(pairs) and pairs[j][0] == pairs[idx][0]:
            j += 1
        avg_rank = 0.5 * (idx + 1 + j)
        for k in range(idx, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        idx = j

    auc = (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)
    return float(auc)


def load_normal_split(split_dir: Path) -> list[SequenceSample]:
    images_root = split_dir / "images"
    if not images_root.exists():
        return []
    episodes = []
    for ep_dir in sorted(path for path in images_root.iterdir() if path.is_dir()):
        frames = sorted(ep_dir.glob("frame_*.png"))
        if len(frames) >= 2:
            episodes.append(
                SequenceSample(
                    split=split_dir.name,
                    episode=ep_dir.name,
                    label=0,
                    frames=frames,
                )
            )
    return episodes


def kl_divergence(
    post_mean: torch.Tensor,
    post_std: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_std: torch.Tensor,
) -> torch.Tensor:
    var_ratio = (post_std.pow(2) + 1e-6) / (prior_std.pow(2) + 1e-6)
    mean_term = ((post_mean - prior_mean).pow(2)) / (prior_std.pow(2) + 1e-6)
    kl = 0.5 * (var_ratio + mean_term - 1.0 - torch.log(var_ratio + 1e-6))
    return kl.sum(dim=-1)


def train_rssm(
    model: RSSMModel,
    device: torch.device,
    windows: list[tuple[np.ndarray, np.ndarray]],
    epochs: int,
    lr: float,
    kl_beta_max: float,
    free_bits: float,
    epoch_eval_fn: Callable[[RSSMModel], dict] | None = None,
    target_train_error: float | None = None,
    target_error_metric: str = "total_loss",
) -> dict:
    if target_error_metric not in {"total_loss", "recon_loss"}:
        raise ValueError(f"Unsupported target_error_metric: {target_error_metric}")
    if not windows:
        raise ValueError("No training windows available")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    total_steps = max(1, epochs * len(windows))
    global_step = 0

    history = []
    early_stop_triggered = False
    stop_reason = "max_epochs_reached"

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(windows)

        recon_losses = []
        kl_losses = []
        total_losses = []

        for seq_np, jnt_np in windows:
            seq = torch.from_numpy(seq_np).to(device)
            jnt = torch.from_numpy(jnt_np).to(device)
            state = model.dynamics.init_state(batch_size=1, device=device)
            optimizer.zero_grad()

            recon_acc = 0.0
            kl_acc = 0.0
            n_steps = 0

            for t in range(1, seq.shape[0]):
                obs_t = seq[t : t + 1]
                action = jnt[t - 1 : t]  # joint positions at t-1 condition prior for t
                out = model.forward_step(state, action, obs_t)
                state = out["post_state"]

                recon_loss = F.mse_loss(out["reconstruction"], obs_t, reduction="mean")
                kl_raw = kl_divergence(
                    out["post_stats"]["mean"],
                    out["post_stats"]["std"],
                    out["prior_stats"]["mean"],
                    out["prior_stats"]["std"],
                ).mean()
                kl_loss = torch.clamp(kl_raw, min=free_bits)

                recon_acc = recon_acc + recon_loss
                kl_acc = kl_acc + kl_loss
                n_steps += 1

            recon_acc = recon_acc / max(1, n_steps)
            kl_acc = kl_acc / max(1, n_steps)

            beta = min(kl_beta_max, kl_beta_max * (global_step / total_steps))
            loss = recon_acc + beta * kl_acc
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            global_step += 1
            recon_losses.append(float(recon_acc.item()))
            kl_losses.append(float(kl_acc.item()))
            total_losses.append(float(loss.item()))

        row = {
            "epoch": epoch,
            "recon_loss": float(np.mean(recon_losses)),
            "kl_loss": float(np.mean(kl_losses)),
            "total_loss": float(np.mean(total_losses)),
        }
        if epoch_eval_fn is not None:
            row.update(epoch_eval_fn(model))
        history.append(row)
        print(
            f"[RSSM] epoch={epoch}/{epochs} recon={row['recon_loss']:.4f} "
            f"kl={row['kl_loss']:.4f} total={row['total_loss']:.4f}",
            flush=True,
        )

        if target_train_error is not None and float(row[target_error_metric]) <= target_train_error:
            early_stop_triggered = True
            stop_reason = "target_train_error_reached"
            break

    return {
        "epochs": epochs,
        "completed_epochs": len(history),
        "lr": lr,
        "kl_beta_max": kl_beta_max,
        "free_bits": free_bits,
        "target_train_error": target_train_error,
        "target_error_metric": target_error_metric,
        "early_stop_triggered": early_stop_triggered,
        "stop_reason": stop_reason,
        "history": history,
    }


def load_phase_train_embeddings(
    phase_train_dir: Path,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load (embeddings, joints) pairs per episode.

    Returns list of (emb [T, D], joints [T, 6]) tuples.
    If joints file is missing, joints are zeros (backward compatible).
    """
    windows = []
    for emb_path in sorted(phase_train_dir.glob("ep*_emb.npy")):
        emb = np.load(emb_path).astype(np.float32)
        if emb.ndim != 2 or emb.shape[0] < 2:
            continue
        jnt_path = emb_path.with_name(emb_path.name.replace("_emb.npy", "_joints.npy"))
        if jnt_path.exists():
            jnt = np.load(jnt_path).astype(np.float32)
        else:
            jnt = np.zeros((emb.shape[0], 6), dtype=np.float32)
        windows.append((emb, jnt))
    return windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase-train", type=Path, default=Path("Code/results/datasets/phase_train"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl-beta-max", type=float, default=1.0)
    parser.add_argument("--free-bits", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-train-error", type=float, default=None)
    parser.add_argument("--target-error-metric", choices=["total_loss", "recon_loss"], default="total_loss")
    parser.add_argument("--checkpoint", type=Path, default=Path("Code/models/rssm/rssm_phase2_2_camera45.pt"))
    parser.add_argument("--report", type=Path, default=Path("Code/results/metrics/phase2/phase2_2_camera45_report.json"))
    args = parser.parse_args()

    set_seed(args.seed)
    windows = load_phase_train_embeddings(args.phase_train)
    if not windows:
        raise FileNotFoundError(f"No episode embeddings found in {args.phase_train}")

    device = torch.device("cpu")
    model = RSSMModel(action_dim=6).to(device)

    log = train_rssm(
        model=model,
        device=device,
        windows=windows,
        epochs=args.epochs,
        lr=args.lr,
        kl_beta_max=args.kl_beta_max,
        free_bits=args.free_bits,
        target_train_error=args.target_train_error,
        target_error_metric=args.target_error_metric,
    )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "epochs": args.epochs,
                "lr": args.lr,
                "kl_beta_max": args.kl_beta_max,
                "free_bits": args.free_bits,
            },
        },
        args.checkpoint,
    )

    report = {
        "phase": "2.2-camera45",
        "input": {"phase_train": args.phase_train.as_posix(), "episode_count": len(windows)},
        "training": log,
        "artifacts": {
            "checkpoint": args.checkpoint.as_posix(),
            "report": args.report.as_posix(),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
