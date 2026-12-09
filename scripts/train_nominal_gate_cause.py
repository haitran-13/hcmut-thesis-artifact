#!/usr/bin/env python3
"""Why the gate opens early on nominal training episodes (reports/train_nominal_gate.md).

  train_nominal_gate_cause.py   writes reports/train_nominal_gate_cause.json

Uses only logged data (sac_s*.log.jsonl, s*/outcomes.jsonl, s*/anomaly_run.log, s*/phase_train/ep*_{alpha,emb}.npy)
and the controller code (camera_detect_c4.py with the run_pw.sh environment):
  - spike rule off (CAM45_ALPHA_X3_SPIKE_HARD=1.0, x3_motion <= 1), prediction term only from TRANSIT step 30,
    so before step 30 alpha = ANFIS(kl, x3_std) * min(1, k/100) unless kl >= 0.65 (ramp bypass).
    alpha_k > k/100 at TRANSIT step k < 30 therefore proves kl >= 0.65 at that step.
  - scene shift: distance of the frame-0 DINOv2 embedding (robot at rest, before any motion of the episode)
    to the mean frame-0 embedding of the first 40 episodes of the run; a jump > 5 between consecutive episodes marks it.
    Test runs (test_b/*/nominal, fresh world per 40-episode cell) are measured against the same reference.
"""
import json
import re
from pathlib import Path

import numpy as np

from score_f import P, transit
from thesis_numbers import first_open

RAMP, BYPASS_FROM = 100, 30


def bypass_at(alpha: np.ndarray, k: int) -> bool:
    return k < BYPASS_FROM and alpha[k - 1] > k / RAMP + 1e-6


def e0(d: Path) -> dict:
    fs = sorted(d.glob("ep*_emb.npy")) or sorted(d.glob("ep*_emb0.npy"))  # emb0: frame-0 row only, as shipped in data/
    return {int(f.name[2:6]): np.load(f)[0] for f in fs}


def seed(s: int) -> dict:
    run = P / f"results/train/s{s}"
    log = {r["ep"]: r for r in map(json.loads, (P / f"results/train/sac_s{s}.log.jsonl").read_text().splitlines())}
    nom = [e for e, r in log.items() if r["fault"] == "nominal"]
    fo = {e: first_open(transit(run, e, "alpha")) for e in nom}
    opened = [e for e in nom if fo[e] is not None]
    early = [e for e in opened if fo[e] < BYPASS_FROM]

    E = e0(run / "phase_train")
    ref = np.mean([E[e] for e in range(40)], 0)
    dist = {e: float(np.linalg.norm(v - ref)) for e, v in E.items()}
    jumps = [e for e in sorted(E) if e > 1 and dist[e] - dist[e - 1] > 5]
    shift = jumps[0] if jumps else None

    # episodes with a TRANSIT timeout and with a Webots joint-limit warning, from the run log
    timeout, warn, ep = set(), set(), None
    for line in (run / "anomaly_run.log").read_text().splitlines():
        if m := re.search(r"rand seed=\d+ episode=(\d+)", line):
            ep = int(m.group(1))
        elif "TRANSIT TIMEOUT" in line:
            timeout.add(ep)
        elif line.startswith("WARNING") and "requested position" in line:
            warn.add(ep)
    out = {
        "transit_timeout_episodes": len(timeout), "joint_limit_warning_episodes": sorted(warn),
        "nominal": len(nom), "opened": len(opened), "opened_before_step30": len(early),
        "opened_before_step30_with_kl_bypass": int(sum(bypass_at(transit(run, e, "alpha"), fo[e]) for e in early)),
        "frame0_dist_median_first40": round(float(np.median([dist[e] for e in range(40)])), 1),
        "scene_shift_episode": shift,
    }
    if shift is not None:
        before = [e for e in nom if e < shift]
        after = [e for e in nom if e > shift]
        prev = log[shift - 1]
        out.update({
            "shift_after_episode": shift - 1, "shift_after_fault": prev["fault"],
            "shift_after_episode_transit_timeout": (shift - 1) in timeout,
            "frame0_dist_median_after": round(float(np.median([dist[e] for e in E if e >= shift])), 1),
            "opened_before_shift": [sum(fo[e] is not None for e in before), len(before)],
            "opened_after_shift": [sum(fo[e] is not None for e in after), len(after)],
        })
    T = e0(P / f"results/test_b/on_s{s}/nominal/phase_train")
    out["test_b_nominal_frame0_dist_median"] = round(float(np.median([np.linalg.norm(v - ref) for v in T.values()])), 1)
    return out


if __name__ == "__main__":
    res = {"source": "results/train (logs, outcomes, phase_train alpha+emb), results/test_b/on_s*/nominal/phase_train emb",
           **{f"s{s}": seed(s) for s in (1, 2, 3)}}
    (P / "reports/train_nominal_gate_cause.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
