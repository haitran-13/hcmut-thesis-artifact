#!/usr/bin/env python3
"""Pure logic of the proposal-weak run (preregistration sections 3.2, 5, 6, 7). numpy only."""
from __future__ import annotations

import numpy as np

Q_STAR = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])  # TRANSIT_POSE of eval_ctrl_anomaly
DELTA_MAX, OBS_DIM, ACT_DIM, W = 0.30, 44, 6, 300
ACT_PEN, R_SCALE, DT = 0.01, 0.1, 0.008
LAMBDA_ACC = 1.7710651804124294e-06  # Report/2026-10-31/c4_v8_lambda_acc.json, as eval_ctrl_v13
TAG = {"obs": OBS_DIM, "act": ACT_DIM, "delta_max": DELTA_MAX, "act_pen": ACT_PEN, "lambda_acc": LAMBDA_ACC,
       "r_scale": R_SCALE, "gate": [0.20, 0.12], "form": "base+alpha*delta"}
FAULTS = ("weak", "jerky", "pause", "vibration")


def gate(on: bool, alpha: float, enter: float = 0.20, exit_: float = 0.12) -> bool:
    """Same latch as _apply_residual_to_target."""
    if not on and alpha >= enter:
        return True
    if on and alpha <= exit_:
        return False
    return on


def gm_delta(base) -> np.ndarray:
    return np.clip(Q_STAR - np.asarray(base, float), -DELTA_MAX, DELTA_MAX)


def oracle_delta(q) -> np.ndarray:
    d = np.zeros(ACT_DIM)
    d[:2] = DELTA_MAX * np.sign(Q_STAR[:2] - np.asarray(q, float)[:2])
    return d


def oracle6_delta(q) -> np.ndarray:
    """Appendix A2: the sign rule of oracle_delta on all six joints."""
    return DELTA_MAX * np.sign(Q_STAR - np.asarray(q, float))


def gq_delta(q) -> np.ndarray:
    """Appendix A3: Gm computed from the measured q."""
    return np.clip(Q_STAR - np.asarray(q, float), -DELTA_MAX, DELTA_MAX)


def nom(q_nom, k: int) -> np.ndarray:
    return q_nom[min(k, len(q_nom) - 1)]


def obs(q, hist, prev_u, k: int, alpha: float, q_nom) -> np.ndarray:
    """q (6), last four q - q* (24), previous u (6), k/300, alpha, q - q_nom(k) (6). No can position."""
    q = np.asarray(q, float)
    return np.concatenate([q, *hist, prev_u, [k / W, float(alpha)], q - nom(q_nom, k)]).astype(np.float32)


def track(q1, k: int, q_nom) -> float:
    """||q_{k+1} - q_nom(k+1)||, counted while k + 1 < W (as v8_rules.Jd8.step)."""
    return float(np.linalg.norm(np.asarray(q1, float) - nom(q_nom, k + 1))) if k + 1 < W else 0.0


def reward(q1, q0, qm1, k: int, applied2: float, q_nom) -> float:
    """r of step k; q0 = q_k, qm1 = q_{k-1} (None at k = 0: no acceleration term); applied2 = ||alpha * delta||^2."""
    acc2 = 0.0 if qm1 is None else float(np.sum(((np.asarray(q1) - 2 * np.asarray(q0) + np.asarray(qm1)) / DT ** 2) ** 2))
    return -(track(q1, k, q_nom) + ACT_PEN * applied2 + LAMBDA_ACC * acc2) / R_SCALE


def tail(q_end, k_end: int, q_nom) -> float:
    """Tracking cost of holding q_end from step k_end + 1 to W - 1 (as v8_rules.Jd8.tail)."""
    return sum(float(np.linalg.norm(np.asarray(q_end, float) - nom(q_nom, j))) for j in range(k_end + 1, W))


def draw_param(seed: int, episode: int, fault: str):
    """Section 5: depends on (seed, episode, fault) only, so every branch meets the same value."""
    r = np.random.default_rng([seed, episode, FAULTS.index(fault)])
    if fault == "jerky":
        return int(r.integers(3, 16))
    if fault == "pause":
        return int(r.integers(20, 91))
    return float(r.uniform(*{"weak": (0.1, 0.6), "vibration": (0.1, 0.5)}[fault]))


def draw_fault(seed: int, episode: int) -> str:
    """Section 3.2, training mix: uniform over nominal and the four faults."""
    return str(np.random.default_rng([seed, episode, len(FAULTS)]).choice(("nominal",) + FAULTS))
