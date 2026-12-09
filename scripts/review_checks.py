#!/usr/bin/env python3
"""Review checks, from logged data only; post-hoc, descriptive.

  review_checks.py   writes reports/review_checks.json

  - after_halt: frame-0 embedding distance (as train_nominal_gate_cause.py) after a halted vs a non-halted episode, all
    seeded cells of dev, test_b and abl; halt rate of the next episode in the halting cells of test_b (Fisher exact).
  - speed_not_halted: every speed episode of test_b on_s* that was not halted: alpha run against the 0.90 x 8 rule.
  - nominal_gate: every nominal episode of test_b where the gate opened (open step, max alpha, steps >= 0.20, KL ramp bypass).
  - wall_clock: wall-clock seconds per simulated second, from the camera log (t = wall time, step x 8 ms = simulation time).
  - wilson: Wilson 95 % interval of 39/40 (halts of policy seed 3 on speed).
"""
import json
import re

import numpy as np
from scipy.stats import fisher_exact

from score_f import DEV_BRANCHES, DT, P, rows, stopped, transit, wilson
from thesis_numbers import first_open
from train_nominal_gate_cause import bypass_at, e0

HALT_A, HALT_N, OPEN = 0.90, 8, 0.20


def all_rows(cell) -> dict:
    """All episodes including ep0 (rows() drops it), to know whether the episode before ep1 was halted."""
    return {r["episode"]: r for r in (json.loads(l) for l in (cell / "outcomes.jsonl").read_text().splitlines() if l.strip())}


def after_halt() -> dict:
    E1 = e0(P / "results/train/s1/phase_train")
    ref = np.mean([E1[e] for e in range(40)], 0)
    far = {"after_halt": [0, 0], "after_no_halt": [0, 0]}  # [frame-0 distance > 9.9, episodes]
    for d in sorted(P.glob("results/[dta]*/*/*/phase_train")):
        if d.parts[-4] not in ("dev", "test_b", "abl"):
            continue
        E, R = e0(d), all_rows(d.parent)
        for e in E:
            if e > 0 and e - 1 in R:
                g = far["after_halt" if stopped(R[e - 1]) else "after_no_halt"]
                g[0] += int(np.linalg.norm(E[e] - ref) > 9.9)
                g[1] += 1
    nxt = {}
    for cell in ("off/jerky", "off/pause", "off90/jerky", "off90/pause"):
        R0, R = all_rows(P / "results/test_b" / cell), rows(P / "results/test_b" / cell)
        t = {h: [sum(stopped(R[e]) for e in R if stopped(R0[e - 1]) == h), sum(stopped(R0[e - 1]) == h for e in R)] for h in (True, False)}
        nxt[cell] = {"halted_after_halt": t[True], "halted_after_no_halt": t[False],
                     "fisher_p": float(fisher_exact([[t[True][0], t[True][1] - t[True][0]], [t[False][0], t[False][1] - t[False][0]]])[1])}
    return {"frame0_dist_gt_9.9": far, "next_episode_halt": nxt}


def longest_run(a: np.ndarray, thr: float) -> tuple:
    best, end, run = 0, None, 0
    for k, v in enumerate(a):
        run = run + 1 if v >= thr else 0
        if run > best:
            best, end = run, k
    return best, end


def speed_not_halted() -> dict:
    out = {}
    for p in ("on_s1", "on_s2", "on_s3"):
        c = P / "results/test_b" / p / "speed"
        R = rows(c)
        for e, r in R.items():
            if stopped(r):
                continue
            a = transit(c, e, "alpha")
            run, end = longest_run(a, HALT_A)
            out[f"{p}/ep{e}"] = {
                "placed": r["placed"], "transit_steps": r["transit_steps"], "transit_timed_out": r["transit_timed_out"],
                "first_step_alpha_ge_0.90": int(np.argmax(a >= HALT_A)) if (a >= HALT_A).any() else None,
                "longest_run_ge_0.90": run, "longest_run_last_step": end, "run_needed": HALT_N,
                "alpha_median_after_step_60": float(np.median(a[60:])), "alpha_min_after_step_60": float(a[60:].min()),
                "residual_mag_mean": r["residual_mag_mean"], "residual_mag_max": r["residual_mag_max"],
                "halted_episodes_transit_steps": sorted({x["transit_steps"] for x in R.values() if stopped(x)})}
    return out


def nominal_gate() -> dict:
    out = {}
    for b in DEV_BRANCHES:
        c = P / "results/test_b" / b / "nominal"
        R, eps = rows(c), []
        for e in sorted(R):
            a = transit(c, e, "alpha")
            k = first_open(a)
            if k is not None:
                eps.append({"episode": e, "open_step": k, "alpha_max": float(a.max()), "steps_ge_0.20": int((a >= OPEN).sum()),
                            "kl_ramp_bypass": bool(bypass_at(a, k)), "halted": stopped(R[e])})
        out[b] = {"n": len(R), "opened": len(eps), "episodes": eps}
    return out


def wall_clock() -> dict:
    ratio = {}
    for log in sorted(P.glob("results/test_b/*/*/anomaly_run.log")):
        last = None
        for m in re.finditer(r"\[Cam45-Detect\] step=\s*(\d+) .* t=([\d.]+)s", log.read_text()):
            last = m
        if last:
            ratio[str(log.parent.relative_to(P / "results/test_b"))] = float(last[2]) / (int(last[1]) * DT)
    v = np.array(list(ratio.values()))
    return {"per_cell": ratio, "cells": len(v), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "note": "Webots --mode=fast --no-rendering, machine 1; wall seconds per simulated second over a whole cell"}


if __name__ == "__main__":
    lo, hi = wilson(39, 40)
    res = {"source": "results/{dev,test_b,abl,train/s1} outcomes.jsonl, phase_train npy, anomaly_run.log",
           "after_halt": after_halt(), "speed_not_halted": speed_not_halted(), "nominal_gate": nominal_gate(),
           "wall_clock": wall_clock(), "wilson_39_of_40": {"rate": 39 / 40, "lo": float(lo), "hi": float(hi)}}
    (P / "reports/review_checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "wall_clock"} | {"wall_clock": {k: v for k, v in res["wall_clock"].items() if k != "per_cell"}}, indent=1))
