#!/usr/bin/env python3
"""Shared v8 rules: trainer, eval_ctrl_v8 stop layer, stop-rule generator, offline replay, scorer
(Report/2026-10-30/v8_dev_plan.md 3.3, 4, 7). numpy only; torch only to read q_ref.

- alpha: same as camera_detect._v7_alpha (fix F2). u_q = q / (c s(k)), q = ||joints - q_ref[k]||; u_KL = kl_win / q99[0];
  knots 1, (1 + M) / 2, M; 3 x 3 consequents. k = 0-based TRANSIT step (detector s - 1).
- StopRules.step(q, alpha, k): q = joints at start of TRANSIT step k (as CAM45_TRANSIT_QLOG records), alpha = value the
  controller reads at step k (one step behind detector, c4_alpha_lag.json). Call at every k from 0, in order.
  J: joint accel (q_k - 2 q_{k-1} + q_{k-2}) / dt^2 above k_a * A_max(j), any j in j_joints, from k = 2.
     j_joints = j0-j3 (fix after freeze 31/10: wrist j4, j5 barely move in TRANSIT, tiny A_max, J fires too easily).
     peak_ratio = max a / (k_a A_max) over the same joints.
  P: only while alpha >= enter, k >= N, ||q_k - TRANSIT_POSE|| > tol. Fires if progress d_{k-N} - d_k < r * nominal
     progress at same k (d_nom from q_ref, last row held past the end) and that nominal progress > 0.
  C (v9, added 01/11 after dev v8 data; off by default): alpha >= c_alpha for c_consec steps in a row, counted from
     k >= c_start -> "critical_stop" (v9_design 2, 8). c_alpha, c_consec, c_start required when use_c; no defaults.
Self-check, no Webots: python3 Code/scripts/v8_rules.py --check Code/results/c4_dev7_20261029
  offline alpha vs online alpha in ep*_v6.npy (column 3) of every v7-json run; J, P, C on synthetic data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TRANSIT_POSE = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
V7_JSON = REPO / "Code/models/anfis/v7_unsup_c4_fix.json"
V6_CKPT = REPO / "Code/models/anfis/anfis_v6ens_c4_mean.pt"
STOP_JSON = REPO / "Code/models/v8_stop_rules.json"


def run_path(p: str) -> Path:
    """Manifest log_root: machine-1 absolute path as written, else mapped into this repo."""
    p = str(p).replace("\\", "/")
    return Path(p) if Path(p).exists() or "/Code/results/" not in p else REPO / "Code/results" / p.split("/Code/results/", 1)[1]


def manifest_runs(man: Path) -> list[tuple[str, Path]]:
    return [(s, run_path(r)) for s, r in (l.split("\t") for l in Path(man).read_text().splitlines()[1:])]


def load_detector(v7_json: Path = V7_JSON, v6_ckpt: Path = V6_CKPT) -> dict:
    import torch
    P = json.load(open(v7_json))
    q_ref = np.asarray(torch.load(v6_ckpt, map_location="cpu", weights_only=False)["q_ref"], float)
    return {"q99": np.asarray(P["q99"], float), "M": float(P["M"]), "centers": np.asarray(P["centers"], float),
            "s_k": np.asarray(P["s_k"], float), "c": float(P["c"]), "q_ref": q_ref}


def q_ref_at(det: dict, k: int) -> np.ndarray:
    return det["q_ref"][min(k, len(det["q_ref"]) - 1)]


def q_dev(det: dict, joints, k: int) -> float:
    return float(np.linalg.norm(np.asarray(joints, float) - q_ref_at(det, k)))


def _mf(u: float, M: float) -> np.ndarray:
    c = (1 + M) / 2
    low, high = min(max((c - u) / (c - 1), 0.0), 1.0), min(max((u - c) / (M - c), 0.0), 1.0)
    return np.array([low, 1 - low - high, high])


def alpha(det: dict, kl_win: float, q: float, k: int) -> float:
    uq = q / (det["c"] * det["s_k"][min(k, len(det["s_k"]) - 1)])
    w = np.outer(_mf(uq, det["M"]), _mf(kl_win / det["q99"][0], det["M"]))  # rows q, cols KL
    return float((w * det["centers"]).sum() / w.sum())


def load_stop_rules(path: Path = STOP_JSON) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path} missing: generate it first (Code/scripts/c4_v8_stop_rules.py gen, machine 1)")
    return json.load(open(path))


class StopRules:
    def __init__(self, P: dict, use_j: bool = True, use_p: bool = True, use_c: bool = False):
        self.j = list(P["j_joints"])  # joints rule J checks
        self.a_lim = P["k_a"] * np.asarray(P["a_max"], float)[self.j]
        self.dt, self.N, self.r, self.enter, self.tol = P["dt"], int(P["N"]), P["r"], P["enter"], P["tol"]
        self.d_nom = np.asarray(P["d_nom"], float)
        self.use_j, self.use_p, self.use_c = use_j, use_p, use_c
        if use_c:  # v9, added 01/11 after dev v8 data; KeyError if rules json lacks keys (rerun gen)
            self.c_alpha, self.c_consec, self.c_start = P["c_alpha"], int(P["c_consec"]), int(P["c_start"])
        self.q, self.d, self.peak_ratio, self.c_n = [], [], 0.0, 0

    def _dn(self, k: int) -> float:
        return float(self.d_nom[min(k, len(self.d_nom) - 1)])

    def step(self, q, alpha_k: float, k: int) -> str | None:
        assert k == len(self.d), "call step at every k from 0, in order"
        q = np.asarray(q, float)
        self.q = (self.q + [q])[-3:]
        self.d.append(float(np.linalg.norm(q - TRANSIT_POSE)))
        if len(self.q) == 3:
            a = np.abs(self.q[2] - 2 * self.q[1] + self.q[0])[self.j] / self.dt ** 2
            self.peak_ratio = max(self.peak_ratio, float((a / self.a_lim).max()))
            if self.use_j and (a > self.a_lim).any():
                return "joint_limit_stop"
        if self.use_p and alpha_k >= self.enter and k >= self.N and self.d[k] > self.tol:
            p_nom = self._dn(k - self.N) - self._dn(k)
            if p_nom > 0 and self.d[k - self.N] - self.d[k] < self.r * p_nom:
                return "no_progress_stop"
        if self.use_c:  # v9, added 01/11 after dev v8 data
            self.c_n = self.c_n + 1 if (k >= self.c_start and alpha_k >= self.c_alpha) else 0
            if self.c_n >= self.c_consec:
                return "critical_stop"
        return None


class Jd8:
    """v9, added 01/11 after dev v8 data: trainer metric (b) (v9_code_spec 4, tail metric).
    sum = sum_{j<W} ||q_j - q_ref[min(j, last)]|| over q_0..q_k_end, last row held = W x scorer jd8.
    Call first(q_0) once, step(q_{k+1}, k) after each step, tail(q_end, k_end) once at end; each returns its term."""

    def __init__(self, q_ref, W: int = 300):
        self.q_ref, self.W, self.sum = q_ref, W, 0.0

    def d(self, q, j: int) -> float:
        return float(np.linalg.norm(np.asarray(q, float) - self.q_ref[min(j, len(self.q_ref) - 1)]))

    def first(self, q0) -> float:
        self.sum += (t := self.d(q0, 0))
        return t

    def step(self, q1, k: int) -> float:  # q1 = q_{k+1}; counted only while k + 1 <= W - 1
        self.sum += (t := self.d(q1, k + 1) if k + 1 < self.W else 0.0)
        return t

    def tail(self, q_end, k_end: int) -> float:  # 0 when k_end >= W - 1 (episode cut by time)
        self.sum += (t := sum(self.d(q_end, j) for j in range(k_end + 1, self.W)))
        return t


def dev_obs(q, k: int, q_ref) -> np.ndarray:
    """v10 obs, added 01/11 after K-train v9 fail (v9_design.md 12.1):
    e_k = q_k - q_ref[min(k, last)], 6-dim deviation from nominal. Trainer (QDET) and eval (DET) both call this."""
    ref = np.asarray(q_ref, float)
    return np.asarray(q, float) - ref[min(k, len(ref) - 1)]


def eff_alpha(
    a_raw: float,
    q,
    k: int,
    q_ref,
    q_prev=None,
    eps_dead: float = 0.05,
    eps_scale: float = 0.10,
    v_safe: float = 0.015,
) -> float:
    """v10 gate, added 01/11 after K-train v10 fail (v9_design.md 12.3-12.4): stall-and-lag alpha, M3 -> M4 interface.
    gain_lag = tanh(lag / eps_scale), lag = max(0, d_cur - d_nom - eps_dead): 0 near nominal (vibration).
    gain_stall = clip((v_safe - dp) / v_safe, 0, 1), dp = d_prev - d_cur toward TRANSIT_POSE: 0 when advancing
    at >= v_safe rad/step (mild speed, free jerky steps).
    Full alpha only when the arm lags AND stalls (pause, jerky hold)."""
    q_arr = np.asarray(q, float)
    ref = q_ref["q_ref"] if isinstance(q_ref, dict) else np.asarray(q_ref, float)
    ref_k = ref[min(k, len(ref) - 1)]
    d_cur = float(np.linalg.norm(q_arr - TRANSIT_POSE))
    d_nom = float(np.linalg.norm(ref_k - TRANSIT_POSE))
    lag = max(0.0, d_cur - d_nom - eps_dead)
    if lag <= 0.0:
        return 0.0
    gain_lag = float(np.tanh(lag / max(eps_scale, 1e-6)))
    if q_prev is not None and k > 0:
        d_prev = float(np.linalg.norm(np.asarray(q_prev, float) - TRANSIT_POSE))
        dp = d_prev - d_cur  # > 0 when moving toward TRANSIT_POSE
        stall_ratio = max(0.0, (v_safe - dp) / max(v_safe, 1e-6))
        gain_stall = float(np.clip(stall_ratio, 0.0, 1.0))
    else:
        gain_stall = 0.0 if k == 0 else 1.0
    return float(a_raw) * gain_lag * gain_stall


def tail_check(q_ref, W: int = 300) -> None:
    """Jd8 vs scorer formula (c4_closedloop_v8_score.load_dir: qp holds last row, q_ref[min(k, 64)]) on synthetic
    q_0..q_k_end: reached at 40, stopped at 25, cut at 300. No Webots."""
    rng = np.random.default_rng(0)
    for name, k_end in (("reached", 40), ("stopped", 25), ("300 steps", 300)):
        q = TRANSIT_POSE + np.cumsum(rng.normal(0.0, 0.02, (k_end + 1, 6)), 0)
        j = Jd8(q_ref, W)
        j.first(q[0])
        for k in range(k_end):
            j.step(q[k + 1], k)
        t = j.tail(q[k_end], k_end)
        qp = q[np.minimum(np.arange(W), len(q) - 1)]
        want = W * float(np.linalg.norm(qp - q_ref[np.minimum(np.arange(W), 64)], axis=1).mean())
        assert abs(j.sum - want) < 1e-9, f"tail case {name}: {j.sum} vs {want}"
        assert (t == 0.0) == (k_end >= W - 1), f"tail case {name}: tail {t}"
    print("tail: 3 cases (reached, stopped, 300 steps) match the scorer jd8, < 1e-9")


def _check(root: Path) -> None:
    det = load_detector()
    worst, n = 0.0, 0
    for man in sorted(root.glob("*/manifest.tsv")):
        if man.parent.name.startswith("W3"):  # W3, W3stop ran the hard-KL json, not v7
            continue
        for _, run in manifest_runs(man):
            for v6p in sorted((run / "on/phase_train").glob("ep*_v6.npy"))[1:3]:  # two episodes per run is enough
                v = np.load(v6p)
                ph = (v6p.parent / v6p.name.replace("_v6.npy", "_phases.txt")).read_text().split()
                k = -1
                for t, p in enumerate(ph):
                    k = k + 1 if p == "TRANSIT" else -1
                    if k >= 0 and np.isfinite(v[t, 1]):
                        worst = max(worst, abs(alpha(det, float(v[t, 1]), float(v[t, 2]), k) - float(v[t, 3])))
                        n += 1
    assert n > 1000, f"only {n} TRANSIT frames found under {root}"
    assert worst < 1e-6, f"alpha differs from the online log by {worst}"
    print(f"alpha: {n} TRANSIT frames, max |offline - online| = {worst:.2e}")
    P = {"k_a": 1.5, "a_max": [1000.0] * 6, "j_joints": [0, 1, 2, 3], "dt": 0.008, "N": 5, "r": 0.5, "enter": 0.20, "tol": 0.08,
         "d_nom": list(np.linspace(1.5, 0.0, 20)),
         "c_alpha": 0.8, "c_consec": 5, "c_start": 5}  # a stall from 3.8 rad/s gives 478 rad/s^2 < 1.5 x 1000: only P can fire
    qs = [TRANSIT_POSE + (1.5 - 0.075 * k) / np.sqrt(6) for k in range(20)]  # nominal-speed approach, no stop
    s = StopRules(P)
    assert all(s.step(q, 0.9, k) is None for k, q in enumerate(qs)), "nominal approach must not stop"
    s = StopRules(P)
    assert all(s.step(qs[min(k, 6)], 0.10, k) is None for k in range(15)), "a stall with alpha < enter must not stop"
    s = StopRules(P)
    assert [s.step(qs[min(k, 6)], 0.30, k) for k in range(15)].count("no_progress_stop") > 0, "a stall with alpha >= enter must stop"
    s = StopRules(P)
    jolt = [qs[0], qs[0], qs[0] + 0.2]  # 0.2 rad in one step from rest = 3125 rad/s^2 > 1.5 x 1000
    assert [s.step(q, 0.0, k) for k, q in enumerate(jolt)][-1] == "joint_limit_stop" and s.peak_ratio > 1
    s = StopRules(P)
    wrist = [qs[0], qs[0], qs[0] + 0.2 * np.eye(6)[5]]  # the same jolt on the wrist joint j5 only: J does not check it
    assert [s.step(q, 0.0, k) for k, q in enumerate(wrist)][-1] is None and s.peak_ratio == 0, "J must skip j4, j5"
    still = [TRANSIT_POSE] * 20  # at the destination: P cannot fire (d <= tol), J sees no acceleration
    for use_c, want in ((True, 9), (False, None)):  # v9: alpha 0.9 from k = 0, counted from k = 5, 5th step is k = 9
        s = StopRules(P, use_c=use_c)
        fired = [k for k, q in enumerate(still) if s.step(q, 0.9, k)]
        assert (fired[0] if fired else None) == want, f"C use_c={use_c}: fired at {fired}"
    s = StopRules(P, use_c=True)  # one step with alpha < 0.8 resets the counter: 8..12 are the next 5 -> fires at 12
    fired = [k for k, q in enumerate(still) if s.step(q, 0.5 if k == 7 else 0.9, k)]
    assert fired[0] == 12, f"C counter reset: fired at {fired}"
    print("stop rules: synthetic J, P and C checks OK")
    tail_check(det["q_ref"])
    assert dev_obs(TRANSIT_POSE, 0, det["q_ref"]).shape == (6,)
    assert np.allclose(dev_obs(det["q_ref"][10], 10, det["q_ref"]), 0.0)
    assert np.allclose(dev_obs(det["q_ref"][-1] + 0.1, 1000, det["q_ref"]), 0.1)
    print("dev_obs: shape and clipping checks OK")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, required=True, help="dev v7 closed-loop root, e.g. Code/results/c4_dev7_20261029")
    _check(ap.parse_args().check)
    print("ALL OK")
