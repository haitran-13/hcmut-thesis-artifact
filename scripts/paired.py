#!/usr/bin/env python3
"""Paired sensitivity analysis of block B (review check; post-hoc, descriptive; A6.5 criteria and test_b.json unchanged).

  paired.py            writes reports/paired.json; stops, nothing written, when it exists
  paired.py selftest   coverage and reduction checks of the paired interval, no data
  paired.py latex      prints the LaTeX rows of the thesis tables from reports/paired.json and reports/test_b.json

The branches of block B meet the same fault parameter at the same episode (A6.5), so each comparison is a 2x2 table of
success/failure per episode pair, on the episodes valid in all 7 branches (the set E of score_f.score_test_b).
  - per fault and policy: Newcombe (1998, Stat Med 17:2635) method 10, square-and-add of Wilson intervals with the
    phi correlation, phi numerator max(ad - bc - n/2, 0) when ad - bc > n/2, ad - bc when ad - bc < 0, else 0
    (as described by Fagerland, Lydersen and Laake 2014, Stat Med 33:2850); phi = 0 when a margin is 0, which covers
    the cells where both branches succeed (or fail) in every episode.
  - pooled over the four recoverable faults: mean of the per-fault differences (equal weight per fault), 95 % percentile
    interval from 10 000 bootstrap resamples of episode pairs within each fault (seed 0, as A7).
"""
import json
import sys
from pathlib import Path

import numpy as np

from score_f import DEV_BRANCHES, P, on_time, rows, wilson

REC, POL = ("weak", "jerky", "pause", "vibration"), ("on_s1", "on_s2", "on_s3")
PAIRS = {"3_on_vs_off": [(p, "off") for p in POL], "4_on_vs_gq90": [(p, "gq90") for p in POL],
         "off90_vs_off": [("off90", "off")], "on_vs_off90": [(p, "off90") for p in POL]}
OUT = {"rsr": lambda r: bool(r["placed"]), "rsr_on_time": on_time}
B, SEED = 10_000, 0


def paired_newcombe(a: int, b: int, c: int, d: int) -> dict:
    """p1 - p2 for pairs (a: both succeed, b: only 1, c: only 2, d: both fail) with the method-10 95 % interval."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    (l1, u1), (l2, u2) = wilson(a + b, n), wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = a * d - b * c
    num = num - n / 2 if num > n / 2 else (num if num < 0 else 0)
    phi = num / np.sqrt(den) if den else 0.0
    t = p1 - p2
    lo = t - np.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    hi = t + np.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return {"a": a, "b": b, "c": c, "d": d, "n": n, "diff": float(t), "lo": float(lo), "hi": float(hi), "phi": float(phi)}


def table(x: np.ndarray, y: np.ndarray) -> tuple:
    return int(np.sum(x & y)), int(np.sum(x & ~y)), int(np.sum(~x & y)), int(np.sum(~x & ~y))


def compute(root: Path = P / "results/test_b") -> dict:
    R = {(b, f): rows(root / b / f) for b in DEV_BRANCHES for f in REC}
    E = {f: sorted(set.intersection(*(set(R[b, f]) for b in DEV_BRANCHES))) for f in REC}
    rng = np.random.default_rng(SEED)
    idx = {f: rng.integers(0, len(E[f]), (B, len(E[f]))) for f in REC}  # same resamples for every comparison
    res = {"source": f"{root.relative_to(P) if root.is_relative_to(P) else root}/*/{{weak,jerky,pause,vibration}}/outcomes.jsonl; episodes valid in all 7 branches",
           "E": {f: len(v) for f, v in E.items()}, "bootstrap": {"resamples": B, "seed": SEED}, "comparisons": {}}
    for name, pairs in PAIRS.items():
        for b1, b2 in pairs:
            for m, fn in OUT.items():
                s = {(b, f): np.array([fn(R[b, f][e]) for e in E[f]]) for b in (b1, b2) for f in REC}
                per = {f: paired_newcombe(*table(s[b1, f], s[b2, f])) for f in REC}
                boot = np.mean([s[b1, f][idx[f]].mean(1) - s[b2, f][idx[f]].mean(1) for f in REC], 0)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                res["comparisons"][f"{name}/{b1}-{b2}/{m}"] = {
                    "per_fault": per, "n_cells_all_success_both": sum(v["a"] == v["n"] for v in per.values()),
                    "pooled": {"diff": float(np.mean([per[f]["diff"] for f in REC])), "lo": float(lo), "hi": float(hi)}}
    c = res["comparisons"]
    res["criteria_paired"] = {
        "3_lower_gt_0": {p: c[f"3_on_vs_off/{p}-off/rsr"]["pooled"]["lo"] > 0 and c[f"3_on_vs_off/{p}-off/rsr_on_time"]["pooled"]["lo"] > 0 for p in POL},
        "4_on_time_lower_gt_minus_0.10": {p: c[f"4_on_vs_gq90/{p}-gq90/rsr_on_time"]["pooled"]["lo"] > -0.10 for p in POL}}
    return res


def selftest() -> None:
    # phi = 0 (a margin is 0) reduces to the independent-proportions interval of score_f.newcombe
    from score_f import newcombe
    r, q = paired_newcombe(40, 0, 0, 0), newcombe(40, 40, 40, 40)
    assert abs(r["lo"] - q["lo"]) < 1e-12 and abs(r["hi"] - q["hi"]) < 1e-12
    # coverage near 95 % for correlated pairs, n = 40
    rng = np.random.default_rng(1)
    for p1, p2, rho in ((0.9, 0.8, 0.5), (0.7, 0.7, 0.3), (0.95, 0.6, 0.2)):
        hit = 0
        for _ in range(4000):
            z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 40)
            from scipy.stats import norm
            x, y = z[:, 0] < norm.ppf(p1), z[:, 1] < norm.ppf(p2)
            v = paired_newcombe(*table(x, y))
            hit += v["lo"] <= p1 - p2 <= v["hi"]
        assert 0.92 <= hit / 4000 <= 0.99, (p1, p2, rho, hit / 4000)
    print("selftest ok")


def latex() -> None:
    """Rows of the thesis tables, from reports/paired.json and reports/test_b.json (no number typed by hand)."""
    pj, tb = json.loads((P / "reports/paired.json").read_text()), json.loads((P / "reports/test_b.json").read_text())
    c, pol, rep = pj["comparisons"], tb["policies"], tb["report"]
    dif = lambda v: "$0.000$" if abs(v) < 5e-4 else f"${v:+.3f}$"
    z = lambda x: 0.0 if abs(x) < 5e-4 else x  # no "-0.000"
    ci = lambda v: f"$[{z(v['lo']):.3f}, {z(v['hi']):.3f}]$"
    rows = []  # (label, policy, registered interval dict, paired key)
    for p, s in zip(POL, "123"):
        rows.append(("RSR, policy $-$ fail-safe halt", s, pol[p]["3_vs_off"]["rsr"]["pooled"], f"3_on_vs_off/{p}-off/rsr"))
    for p, s in zip(POL, "123"):
        rows.append(("On-time RSR, policy $-$ fail-safe halt", s, pol[p]["3_vs_off"]["rsr_on_time"]["pooled"], f"3_on_vs_off/{p}-off/rsr_on_time"))
    for p, s in zip(POL, "123"):
        rows.append(("On-time RSR, policy $-$ rule-based", s, pol[p]["4_vs_gq90"]["rsr_on_time"], f"4_on_vs_gq90/{p}-gq90/rsr_on_time"))
    rows.append(("RSR, raised threshold $-$ fail-safe halt", "--", rep["off90_minus_off"]["rsr"]["pooled"], "off90_vs_off/off90-off/rsr"))
    rows.append(("On-time RSR, raised threshold $-$ fail-safe halt", "--", rep["off90_minus_off"]["rsr_on_time"]["pooled"], "off90_vs_off/off90-off/rsr_on_time"))
    for p, s in zip(POL, "123"):
        rows.append(("RSR, policy $-$ raised threshold", s, rep["on_minus_off90"][p]["rsr"]["pooled"], f"on_vs_off90/{p}-off90/rsr"))
    for p, s in zip(POL, "123"):
        rows.append(("On-time RSR, policy $-$ raised threshold", s, rep["on_minus_off90"][p]["rsr_on_time"]["pooled"], f"on_vs_off90/{p}-off90/rsr_on_time"))
    print("% main table: label & seed & difference & registered (independent) & paired bootstrap")
    for lab, s, reg, k in rows:
        v = c[k]["pooled"]
        assert abs(v["diff"] - reg["diff"]) < 1e-9, k  # same point estimate as the registered analysis
        print(f"{lab} & {s} & {dif(v['diff'])} & {ci(reg)} & {ci(v)} \\\\")
    print("% appendix: fault & comparison & seed 1 & seed 2 & seed 3; cell = b/c, difference [paired interval]")
    for f in REC:
        for lab, key in (("Policy $-$ fail-safe, RSR", "3_on_vs_off/{p}-off/rsr"), ("Policy $-$ fail-safe, on-time", "3_on_vs_off/{p}-off/rsr_on_time"),
                         ("Policy $-$ rule-based, on-time", "4_on_vs_gq90/{p}-gq90/rsr_on_time")):
            cells = []
            for p in POL:
                v = c[key.format(p=p)]["per_fault"][f]
                cells.append(f"{v['b']}/{v['c']}, {dif(v['diff'])} {ci(v)}")
            print(f"{f} & {lab} & " + " & ".join(cells) + " \\\\")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif sys.argv[1:] == ["latex"]:
        latex()
    elif (P / "reports/paired.json").exists():
        sys.exit("reports/paired.json exists; nothing written")
    else:
        out = compute()
        (P / "reports/paired.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: v for k, v in out.items() if k != "comparisons"}, indent=1))
        for k, v in out["comparisons"].items():
            print(f"{k:45s} pooled {v['pooled']['diff']:+.3f} [{v['pooled']['lo']:+.3f}, {v['pooled']['hi']:+.3f}]  all-success cells {v['n_cells_all_success_both']}")
