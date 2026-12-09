#!/usr/bin/env python3
"""Throughput of appendix A7 of the preregistration, description only. Reads results/, writes reports/.
  throughput.py test_b [results_root]   writes reports/throughput_test_b.json: TP table, fault-level bins, paired cycle-time differences
  throughput.py test_a [results_root]   writes reports/throughput_test_a.json: TP table only; exits without writing when results/test_a is missing
  throughput.py selftest
ep0 and INVALID_SUPPLY are left out (rows of score_f.py).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from score_f import A_BRANCHES, DEV_BRANCHES, DEV_FAULTS, P, rows, stopped

PENALTIES = (0, 30, 120)
RANGES = {"weak": (0.1, 0.6), "jerky": (3, 15), "pause": (20, 90), "vibration": (0.1, 0.5)}  # section 5
PAIRS = [(b, "gq90") for b in ("on_s1", "on_s2", "on_s3")] + [(b, "c") for b in ("on_s1", "on_s2", "on_s3")] + [("gq90", "c")]
BOOT = 10_000


def tp(rs: list, R: float):
    t = sum(r["episode_time_s"] + R * stopped(r) for r in rs)
    return 3600 * sum(bool(r["placed"]) for r in rs) / t if t else None


def tp_table(R_: dict) -> dict:
    ref = tp(list(R_["c", "nominal"].values()), 0) if ("c", "nominal") in R_ else None
    out = {}
    for (b, f), r in R_.items():
        v = {f"tp_{R}": tp(list(r.values()), R) for R in PENALTIES}
        v |= {f"rel_{R}": v[f"tp_{R}"] / ref if ref and v[f"tp_{R}"] is not None else None for R in PENALTIES}
        out[f"{b}/{f}"] = {"n": len(r), "placed": sum(bool(x["placed"]) for x in r.values()), "stops": sum(map(stopped, r.values()))} | v
    return out


def bin_of(v: float, lo: float, hi: float) -> int:
    """4 equal bins on [lo, hi]; a value on an inner edge goes to the upper bin, hi goes to the last bin."""
    if not lo <= v <= hi:
        raise ValueError(f"pw_fp {v} outside [{lo}, {hi}]")
    return sum(v >= e - 1e-9 * (hi - lo) for e in np.linspace(lo, hi, 5)[1:4])  # tolerance: linspace(0.1, 0.5, 5)[2] is 0.30000000000000004


def check_fp(R_: dict, f: str, branches) -> None:
    fp = {}
    for b in branches:
        for e, r in R_[b, f].items():
            if fp.setdefault(e, r["pw_fp"]) != r["pw_fp"]:
                raise ValueError(f"{f} episode {e}: pw_fp differs across branches ({fp[e]} vs {r['pw_fp']} at {b})")


def bins(R_: dict, branches) -> dict:
    out = {}
    for f, (lo, hi) in RANGES.items():
        check_fp(R_, f, branches)
        edges = np.linspace(lo, hi, 5)
        out[f] = []
        for i in range(4):
            row = {"bin": i, "lo": float(edges[i]), "hi": float(edges[i + 1]), "branches": {}}
            for b in branches:
                rs = [r for r in R_[b, f].values() if bin_of(r["pw_fp"], lo, hi) == i]
                row["branches"][b] = {"n": len(rs), "T_median": float(np.median([r["episode_time_s"] for r in rs])) if rs else None,
                                      "placed_rate": sum(bool(r["placed"]) for r in rs) / len(rs) if rs else None,
                                      "stop_rate": sum(map(stopped, rs)) / len(rs) if rs else None, "tp_0": tp(rs, 0)}
            out[f].append(row)
    return out


def paired(R_: dict) -> dict:
    out = {}
    for f in RANGES:
        out[f] = {}
        for a, b in PAIRS:
            eps = sorted(e for e in set(R_[a, f]) & set(R_[b, f]) if R_[a, f][e]["placed"] and R_[b, f][e]["placed"])
            d = np.array([R_[a, f][e]["episode_time_s"] - R_[b, f][e]["episode_time_s"] for e in eps])
            if not len(d):
                out[f][f"{a}-{b}"] = {"pairs": 0, "mean": None, "lo": None, "hi": None, "ci": None}
                continue
            m = d[np.random.default_rng(0).integers(0, len(d), (BOOT, len(d)))].mean(axis=1)
            lo, hi = float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
            out[f][f"{a}-{b}"] = {"pairs": len(d), "mean": float(d.mean()), "lo": lo, "hi": hi, "ci": f"[{lo:.4f}, {hi:.4f}]"}  # ASCII minus: (-0.00005, 0) prints -0.0000
    return out


def load(root: Path, block: str, branches) -> dict:
    return {(b, f): rows(root / block / b / f) for b in branches for f in DEV_FAULTS if (root / block / b / f / ".done").exists()}


def run(block: str, root: Path) -> dict:
    br = {"test_b": DEV_BRANCHES, "test_a": A_BRANCHES}[block]
    R_ = load(root, block, br)
    if len(R_) != len(br) * len(DEV_FAULTS):  # c/nominal is one of them
        raise ValueError(f"{block} has {len(R_)} cells with .done, expected {len(br) * len(DEV_FAULTS)}")
    n = {k: c["n"] for k, c in json.loads((root / f"{block}.json").read_text())["cells"].items()}
    bad = [f"{b}/{f} {len(r)} vs {n.get(f'{b}/{f}')}" for (b, f), r in R_.items() if len(r) != n.get(f"{b}/{f}")]
    if bad:
        raise ValueError(f"episode count differs from {block}.json: {bad}")
    if block == "test_a":
        return {"tp": tp_table(R_)}
    return {"tp": tp_table(R_), "bins": bins(R_, DEV_BRANCHES), "paired": paired(R_)}


def selftest() -> None:
    def ep(e, t, placed=1, stop=False, fp=None):
        return {"episode": e, "episode_time_s": t, "placed": placed, "note": "abort_after_transit x" if stop else "", "transit_timed_out": 0} | ({"pw_fp": fp} if fp is not None else {})
    rs = [ep(1, 2.0), ep(2, 2.0, 0, True)]
    assert tp(rs, 0) == 3600 * 1 / 4.0 and tp(rs, 30) == 3600 / 34.0 and tp([ep(1, 2.0)], 120) == 1800.0
    assert [bin_of(v, 0.1, 0.5) for v in (0.1, 0.2, 0.2999, 0.3, 0.4, 0.5)] == [0, 1, 1, 2, 3, 3]
    assert [bin_of(v, 3, 15) for v in (3, 6, 9, 12, 15, 14.99)] == [0, 1, 2, 3, 3, 3]
    for bad in (0.09, 0.51):
        try:
            bin_of(bad, 0.1, 0.5)
            raise AssertionError("out of range accepted")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        rng = np.random.default_rng(5)
        for blk, brs in (("test_b", DEV_BRANCHES), ("test_a", A_BRANCHES)):
            (root / f"{blk}.json").write_text(json.dumps({"cells": {f"{b}/{f}": {"n": 8} for b in brs for f in DEV_FAULTS}}))
            for b, f in [(b, f) for b in brs for f in DEV_FAULTS]:
                d = root / blk / b / f
                d.mkdir(parents=True)
                (d / ".done").touch()
                lines = [ep(0, 9.0)] + [ep(e, 2.0 + 0.1 * e + (b == "on_s1") * 0.5 + rng.random() * 0.01, fp=RANGES[f][0] + (RANGES[f][1] - RANGES[f][0]) * e / 8 if f in RANGES else None,
                                          placed=0 if (b == "off" and e == 3) else 1, stop=(b == "off" and e == 3)) for e in range(1, 9)]
                lines.append(ep(9, 2.0) | {"note": "INVALID_SUPPLY x"})
                (d / "outcomes.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
        r1, r2 = run("test_b", root), run("test_b", root)
        assert r1 == r2, "bootstrap not reproducible"
        assert r1["tp"]["c/nominal"]["n"] == 8 and r1["tp"]["c/nominal"]["rel_0"] == 1.0
        off = r1["tp"]["off/weak"]
        assert off["placed"] == 7 and off["stops"] == 1 and off["tp_30"] < off["tp_0"] and off["tp_120"] < off["tp_30"]
        for f in ("jerky", "pause"):  # fp at 1/8..8/8 of the range: 2/8, 4/8, 6/8 sit on inner edges and 8/8 on hi
            assert [row["branches"]["c"]["n"] for row in r1["bins"][f]] == [1, 2, 2, 3], r1["bins"][f]
        assert all(v["ci"] == f"[{v['lo']:.4f}, {v['hi']:.4f}]" for x in r1["paired"].values() for v in x.values())
        assert run("test_a", root)["tp"]["on_s3/speed"]["n"] == 8
        out_a = P / "reports" / "throughput_test_a.json"
        before = out_a.stat().st_mtime_ns if out_a.exists() else None
        cli = lambda: subprocess.run([sys.executable, __file__, "test_a", str(root)], capture_output=True, text=True)
        (root / "test_a" / "on_s2" / "pause" / ".done").unlink()
        r = cli()
        assert r.returncode == 1 and "29 cells" in r.stderr, r.stderr
        (root / "test_a" / "on_s2" / "pause" / ".done").touch()
        (root / "test_a.json").write_text(json.dumps({"cells": {f"{b}/{f}": {"n": 7 if (b, f) == ("off", "pause") else 8} for b in A_BRANCHES for f in DEV_FAULTS}}))
        r = cli()
        assert r.returncode == 1 and "off/pause 8 vs 7" in r.stderr, r.stderr
        assert (out_a.stat().st_mtime_ns if out_a.exists() else None) == before, "failed run wrote a report"
        (root / "test_b.json").write_text(json.dumps({"cells": {f"{b}/{f}": {"n": 9 if (b, f) == ("c", "weak") else 8} for b in DEV_BRANCHES for f in DEV_FAULTS}}))
        try:
            run("test_b", root)
            raise AssertionError("episode count mismatch accepted")
        except ValueError as e:
            assert "c/weak 8 vs 9" in str(e)
        (root / "test_b.json").write_text(json.dumps({"cells": {f"{b}/{f}": {"n": 8} for b in DEV_BRANCHES for f in DEV_FAULTS}}))
        pd = r1["paired"]["weak"]["on_s1-c"]
        assert pd["pairs"] == 8 and abs(pd["mean"] - 0.5) < 0.02 and pd["lo"] <= pd["mean"] <= pd["hi"]
        assert r1["paired"]["weak"]["on_s1-gq90"]["pairs"] == 8
        p = root / "test_b" / "gq90" / "jerky" / "outcomes.jsonl"
        p.write_text(p.read_text().replace('"pw_fp": 4.5', '"pw_fp": 4.6', 1))
        try:
            run("test_b", root)
            raise AssertionError("pw_fp mismatch accepted")
        except ValueError as e:
            assert "pw_fp differs" in str(e)
    print("selftest ok")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
        sys.exit(0)
    if what not in ("test_b", "test_a"):
        sys.exit(__doc__)
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else P / "results"
    if not (root / what).is_dir():
        sys.exit(f"{root / what} does not exist, nothing written")
    try:
        out = run(what, root)
    except (ValueError, OSError) as e:
        sys.exit(f"{e}; nothing written")
    (P / "reports" / f"throughput_{what}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["tp"], indent=1))
