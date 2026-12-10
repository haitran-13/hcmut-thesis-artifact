#!/usr/bin/env python3
"""Thesis numbers N1, N1b, N2, N4-N10, N12 of the thesis number plan (N3 not computed).

Reads results/, q_nom.npy and results/train/sac_s*.pt only. Writes reports/thesis_numbers.json and reports/figures/train_return.png.
Numbers already in reports/test_b.json, test_a.json and throughput_test_{a,b}.json that are recomputed here are checked first; on any
mismatch nothing is written and the exit code is 1.

Usage: python3 scripts/thesis_numbers.py [selftest]. When reports/thesis_numbers.json exists, the numbers and checks still run and print, nothing
is written unless TN_REWRITE=1 (the old json and figure moved to reports/old/<name>.<time> first).
"""
import datetime
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from score_f import A_BRANCHES, DEV_BRANCHES, DEV_FAULTS, P, acc_rms, gate_opened, jd8, on_time, rows, stopped, transit, wilson

REC, POL = ("weak", "jerky", "pause", "vibration"), DEV_BRANCHES[4:]
MODE_NAMES = {"c": "No intervention", "off": "Fail-safe halt", "off90": "Fail-safe, raised threshold", "gq90": "Rule-based correction",
              "on_s1": "SAC policy, seed 1", "on_s2": "SAC policy, seed 2", "on_s3": "SAC policy, seed 3"}  # names used in the thesis text
BLOCKS = {"test_b": DEV_BRANCHES, "test_a": A_BRANCHES}
LAT = re.compile(r"latency=([0-9]+\.[0-9]+)ms")
EXCL = "valid episodes as score_f.rows: ep0 and INVALID_SUPPLY excluded"


def nearest_rank(v, pct: float) -> float:
    s = sorted(v)
    return float(s[max(1, min(math.ceil(pct / 100 * len(s)), len(s))) - 1])


def pcts(v) -> dict:
    return {"n": len(v), "mean": float(np.mean(v)), "p50": nearest_rank(v, 50), "p95": nearest_rank(v, 95), "p99": nearest_rank(v, 99),
            "max": float(max(v))} if len(v) else {"n": 0}


def over(v, limit: float = 100.0) -> dict:
    """Samples strictly above limit (ms) and their share."""
    k = sum(x > limit for x in v)
    return {"limit_ms": limit, "n_over": int(k), "n": len(v), "share": k / len(v) if len(v) else None}


def agg(v) -> dict:
    """Mean, min and max over the three policies (decision 7.7: no standard deviation)."""
    v = [float(x) for x in v]
    return {"values": v, "mean": float(np.mean(v)), "min": min(v), "max": max(v)}


def wil(x: int, n: int) -> dict:
    if not n:
        return {"x": x, "n": 0}
    lo, hi = wilson(x, n)
    return {"x": int(x), "n": int(n), "rate": x / n, "lo": float(lo), "hi": float(hi)}


def first_open(alpha: np.ndarray):
    """TRANSIT step at which the gate first opens, with the latch and one-step lag of score_f.gate_opened; None if it never opens."""
    on = False
    for k, a in enumerate(np.concatenate([[0.0], alpha])):
        on = (a >= 0.20) if not on else (a > 0.12)
        if on:
            return k
    return None


class Block:
    def __init__(self, root: Path, name: str, q_nom: np.ndarray):
        self.d, self.br, self.q_nom, self.cache = root / name, BLOCKS[name], q_nom, {}
        self.R = {(b, f): rows(self.d / b / f) for b in self.br for f in DEV_FAULTS}
        self.E = {f: sorted(set.intersection(*(set(self.R[b, f]) for b in self.br))) for f in DEV_FAULTS}

    def arr(self, b: str, f: str, e: int, name: str) -> np.ndarray:
        k = (b, f, e, name)
        if k not in self.cache:
            self.cache[k] = transit(self.d / b / f, e, name)
        return self.cache[k]

    def pairs(self, f: str, b1: str, b2: str) -> dict:
        """jd8 and acc_rms of both branches on episodes valid in both, stopped in neither, >= 3 TRANSIT frames in both (as score_f paired)."""
        ok = [e for e in sorted(set(self.R[b1, f]) & set(self.R[b2, f])) if not stopped(self.R[b1, f][e]) and not stopped(self.R[b2, f][e])]
        keep = [e for e in ok if min(len(self.arr(b1, f, e, "joints")), len(self.arr(b2, f, e, "joints"))) >= 3]
        out = {"pairs": len(keep), "short_transit_skipped": len(ok) - len(keep)}
        for m, fn in (("jd8", lambda v: jd8(v, self.q_nom)), ("acc_rms", acc_rms)):
            x = [fn(self.arr(b1, f, e, "joints")) for e in keep]
            y = [fn(self.arr(b2, f, e, "joints")) for e in keep]
            out[m] = {"first": float(np.mean(x)), "second": float(np.mean(y)), "ratio": float(np.mean(x) / np.mean(y))} if keep else None
        return out


def n1(root: Path) -> dict:
    out = {"source": "latency=XXms of [Cam45-Detect] lines in results/<block>/<mode>/<fault>/anomaly_run.log, all phases, ep0 included",
           "note": "the camera controller prints one sample every 20 camera steps; the sample times its own loop (DINOv2, RSSM, ANFIS, Layer 1), "
                   "not the SAC actor; percentiles nearest-rank",
           "recording_host": json.loads((P / "provenance/recording_host.json").read_text())}
    for blk, br in BLOCKS.items():
        per = {b: [float(x) for f in DEV_FAULTS for x in LAT.findall((root / blk / b / f / "anomaly_run.log").read_text())] for b in br}
        out[blk] = {"per_mode": {b: {**pcts(v), "over_100ms": over(v)} for b, v in per.items()},
                    "pooled": {**pcts(allv := [x for v in per.values() for x in v]), "over_100ms": over(allv)}}
        out[blk]["_all"] = allv
    both = out["test_b"].pop("_all") + out["test_a"].pop("_all")
    out["both_blocks"] = {**pcts(both), "over_100ms": over(both)}
    return out


def cpu() -> str:
    info = Path("/proc/cpuinfo")
    name = next((l.split(":", 1)[1].strip() for l in info.read_text().splitlines() if l.startswith("model name")), "") if info.exists() else ""
    return name or platform.processor() or platform.uname().machine or "unknown"


def n1b(B: Block) -> dict:
    """Actor forward time per seed, on observations replayed from episode 1 of block B jerky under that policy."""
    import torch
    sys.path[:0] = [str(P / "webots/controllers/eval_ctrl_pw"), str(P / "sac")]
    from test_pw import NEW, funcs  # the controller's own _pw_tag and _pw_agent, loaded as test_pw.test_policies
    import pw_core as pc
    src = funcs(NEW)[0]
    out = {"reproduction_host": {"cpu": cpu(), "os": f"{platform.system()} {platform.release()}", "torch": torch.__version__,
                                 "threads": torch.get_num_threads()}, "warmup": 10, "runs": 30,
           "obs_source": "block B <policy>/jerky episode 1: q and alpha of the recorded TRANSIT frames (alpha one step behind, as "
                         "gate_opened), history and previous u replayed with the deterministic actor on gate-open steps; not bit-exact "
                         "controller state, timing only", "per_seed": {}}
    for k in (1, 2, 3):
        g = {"np": np, "Path": Path, "_pc": pc, "_pw": {"agent": None}, "PW_SEED": 0, "PW_TRAIN": False,
             "PW_POLICY": str(P / f"results/train/sac_s{k}.pt"), "PW_QNOM": str(P / "q_nom.npy")}
        exec(src["_pw_tag"] + "\n" + src["_pw_agent"], g)
        ag = g["_pw_agent"]()
        qj, al = B.arr(f"on_s{k}", "jerky", 1, "joints"), B.arr(f"on_s{k}", "jerky", 1, "alpha")
        on, hist, prev, obs = False, [qj[0] - pc.Q_STAR] * 4, np.zeros(pc.ACT_DIM), []
        for t in range(len(qj)):
            if t:
                hist = [qj[t] - pc.Q_STAR] + hist[:3]
            a = float(al[t - 1]) if t else 0.0
            on = pc.gate(on, a)
            if not on or t >= pc.W:
                prev = np.zeros(pc.ACT_DIM)
                continue
            obs.append(pc.obs(qj[t], hist, prev, t, a, B.q_nom))
            prev = np.asarray(ag.select_action(obs[-1], deterministic=True), float)
        real = bool(obs)
        if not real:
            obs = [pc.obs(B.q_nom[0], [B.q_nom[0] - pc.Q_STAR] * 4, np.zeros(pc.ACT_DIM), 0, 0.5, B.q_nom)]
        for i in range(10):
            ag.select_action(obs[i % len(obs)], deterministic=True)
        ms = []
        for i in range(30):
            t0 = time.perf_counter()
            ag.select_action(obs[i % len(obs)], deterministic=True)
            ms.append(1000 * (time.perf_counter() - t0))
        out["per_seed"][f"s{k}"] = {"obs": len(obs), "obs_real": real, **{m: v for m, v in pcts(ms).items() if m != "p99"}}  # 30 runs: P99 = max
    return out


def n2(blocks: dict) -> dict:
    out = {"source": f"alpha of TRANSIT frames (phase_train/ep*_alpha.npy), gate 0.20/0.12 latched as score_f.gate_opened; {EXCL}"}
    for blk, B in blocks.items():
        o = out[blk] = {}
        for b in B.br:
            o[b] = {}
            for f in DEV_FAULTS:
                st = [first_open(B.arr(b, f, e, "alpha")) for e in sorted(B.R[b, f])]
                opened = [s for s in st if s is not None]
                o[b][f] = {"opened": wil(len(opened), len(st)), "first_open_step_median": float(np.median(opened)) if opened else None}
    return out


# TRANSIT step at which each fault starts acting, from eval_ctrl_pw._transit_with_fault and scripts/run_pw.sh
# (weak: PID lowered before step 0; vibration: sinusoid from step 0; speed: velocity limit from step 0;
#  jerky: first hold after CAM45_FAULT_JERKY_ADVANCE = 5 advance steps; pause: CAM45_FAULT_PAUSE_START = 20).
FAULT_ONSET = {"weak": 0, "jerky": 5, "pause": 20, "vibration": 0, "speed": 0}


def latency(first: list, onset: int) -> dict:
    """Steps from fault onset to the first gate opening, over episodes whose gate opened; 8 ms per control step."""
    d = np.array([s - onset for s in first if s is not None], float)
    if not len(d):
        return {"n": 0}
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return {"n": int(len(d)), "median_steps": float(med), "iqr_steps": [float(q1), float(q3)], "min_steps": float(d.min()),
            "max_steps": float(d.max()), "n_before_onset": int((d < 0).sum()), "median_ms": float(med * 8.0)}


def n12(blocks: dict) -> dict:
    """Detection latency without intervention: fault onset to first gate opening (first_open, latch and one-step lag included)."""
    B = blocks["test_b"]
    out = {"source": f"mode c of test_b, first_open on alpha of TRANSIT frames; onset steps {FAULT_ONSET}; {EXCL}",
           "nominal_transit_steps_median": res_n8_nominal(B)}
    for f, k in FAULT_ONSET.items():
        out[f] = latency([first_open(B.arr("c", f, e, "alpha")) for e in sorted(B.R["c", f])], k)
    return out


def res_n8_nominal(B) -> float:
    return float(np.median([len(B.arr("c", "nominal", e, "alpha")) for e in sorted(B.R["c", "nominal"])]))


def n4(blocks: dict) -> dict:
    out = {"source": f"outcomes.jsonl, Wilson 95 % (score_f.wilson); {EXCL}; pooled = sum over weak, jerky, pause, vibration"}
    for blk, B in blocks.items():
        o = out[blk] = {"cells": {}, "pooled_recoverable": {}}
        for b in B.br:
            for f in DEV_FAULTS:
                rs = list(B.R[b, f].values())
                o["cells"][f"{b}/{f}"] = {m: wil(sum(map(fn, rs)), len(rs)) for m, fn in
                                          (("rsr", lambda r: bool(r["placed"])), ("rsr_on_time", on_time), ("stop_rate", stopped))}
            rs = [r for f in REC for r in B.R[b, f].values()]
            o["pooled_recoverable"][b] = {m: wil(sum(map(fn, rs)), len(rs)) for m, fn in
                                          (("rsr", lambda r: bool(r["placed"])), ("rsr_on_time", on_time), ("stop_rate", stopped))}
    return out


def n5(blocks: dict) -> dict:
    out = {"source": "episodes of E (valid in every mode of the block) that the failsafe (off) stops; outcome of each mode on them"}
    for blk, B in blocks.items():
        o = out[blk] = {}
        pool = {b: [0, 0, 0] for b in B.br}
        n_pool = 0
        for f in REC:
            S = [e for e in B.E[f] if stopped(B.R["off", f][e])]
            n_pool += len(S)
            o[f] = {"n_E": len(B.E[f]), "n_off_stopped": len(S), "modes": {}}
            for b in B.br:
                c = [sum(bool(B.R[b, f][e]["placed"]) for e in S), sum(on_time(B.R[b, f][e]) for e in S), sum(stopped(B.R[b, f][e]) for e in S)]
                pool[b] = [x + y for x, y in zip(pool[b], c)]
                o[f]["modes"][b] = {"placed": wil(c[0], len(S)), "on_time": wil(c[1], len(S)), "stopped": c[2]}
        o["pooled_recoverable"] = {"n_off_stopped": n_pool, "modes": {b: {"placed": wil(c[0], n_pool), "on_time": wil(c[1], n_pool), "stopped": c[2]}
                                                                    for b, c in pool.items()}}
    return out


def n6(blocks: dict) -> dict:
    combos = {"test_b": [(p, x) for p in POL for x in ("off90", "gq90", "c")] + [("gq90", "c"), ("gq90", "off90")],
              "test_a": [(p, x) for p in POL for x in ("c", "off")]}
    out = {"source": "jd8 and acc_rms (score_f) of the TRANSIT joints, mean over pairs valid in both modes, stopped in neither, >= 3 frames; "
                     "ratio = first / second"}
    for blk, B in blocks.items():
        out[blk] = {f"{a}/{b}": {f: B.pairs(f, a, b) for f in DEV_FAULTS} for a, b in combos[blk]}
    return out


def n7(blocks: dict) -> dict:
    out = {"source": "share of TRANSIT frames with alpha in [0.2, 0.8), all valid episodes of the cell (as score_f), frames pooled over "
                     "weak, jerky, pause, vibration"}
    for blk, B in blocks.items():
        out[blk] = {}
        for b in B.br:
            al = np.concatenate([B.arr(b, f, e, "alpha") for f in REC for e in sorted(B.R[b, f])])
            out[blk][b] = {"pooled_recoverable_pct": float(100 * np.mean((al >= 0.2) & (al < 0.8))), "frames": len(al)}
    return out


def n8(blocks: dict) -> dict:
    out = {"source": f"transit_steps of outcomes.jsonl, episodes not stopped; {EXCL}"}
    for blk, B in blocks.items():
        out[blk] = {}
        for b in B.br:
            for f in DEV_FAULTS:
                v = [r["transit_steps"] for r in B.R[b, f].values() if not stopped(r)]
                out[blk][f"{b}/{f}"] = {"n": len(v), "median": float(np.median(v)) if v else None, "mean": float(np.mean(v)) if v else None}
    return out


def n9(root: Path) -> dict:
    out = {"source": "return field of results/train/sac_s<k>.log.jsonl, moving average over 50 episodes (value i = mean of episodes i..i+49)"}
    for k in (1, 2, 3):
        r = [json.loads(l)["return"] for l in (root / "train" / f"sac_s{k}.log.jsonl").read_text().splitlines() if l.strip()]
        out[f"s{k}"] = {"episodes": len(r), "ma50": [round(float(x), 3) for x in np.convolve(r, np.ones(50) / 50, "valid")]}
    return out


def plot_n9(d: dict, path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for k in (1, 2, 3):
        v = d[f"s{k}"]["ma50"]
        ax.plot(np.arange(len(v)) + 50, v, label=MODE_NAMES[f"on_s{k}"])
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Return, 50-episode moving average")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return str(path.relative_to(P))


def n10(blocks: dict) -> dict:
    out = {"source": "episodes not stopped: median alpha over their TRANSIT frames; mean of residual_mag_mean (outcomes.jsonl) over the "
                     "episodes not stopped in which the gate opened (score_f.gate_opened); the older mean over all episodes not stopped is "
                     "kept as residual_mag_mean_incl_ungated"}
    for blk, B in blocks.items():
        out[blk] = {}
        for b in B.br:
            for f in REC:
                es = [e for e in sorted(B.R[b, f]) if not stopped(B.R[b, f][e])]
                gated = [e for e in es if gate_opened(B.arr(b, f, e, "alpha"))]
                al = np.concatenate([B.arr(b, f, e, "alpha") for e in es]) if es else np.zeros(0)
                mag = lambda eps: float(np.mean([B.R[b, f][e]["residual_mag_mean"] for e in eps])) if eps else None
                out[blk][f"{b}/{f}"] = {"n": len(es), "alpha_median": float(np.median(al)) if len(al) else None,
                                        "n_gated": len(gated), "n_not_gated": len(es) - len(gated), "residual_mag_mean": mag(gated),
                                        "residual_mag_mean_incl_ungated": mag(es)}
    return out


def check(blocks: dict, res: dict, rep: Path = P / "reports") -> list:
    """Recomputed numbers against the committed reports (or the reports in rep). Returns the mismatches."""
    bad = []
    sub = lambda d, k: None if d is None else d[k]
    near = lambda a, b: a is None and b is None or a is not None and b is not None and abs(a - b) <= 1e-9 * max(1.0, abs(b))
    for blk, B in blocks.items():
        js, tp = json.loads((rep / f"{blk}.json").read_text()), json.loads((rep / f"throughput_{blk}.json").read_text())["tp"]
        for k, c in js["cells"].items():
            b, f = k.split("/")
            cell = res["N4"][blk]["cells"][k]
            for m, want in (("rsr", c["placed"]), ("rsr_on_time", c["on_time"]), ("stop_rate", c["stops"])):
                if cell[m]["x"] != want or cell[m]["n"] != c["n"]:
                    bad.append(f"{blk} {k} {m}: {cell[m]['x']}/{cell[m]['n']} vs {want}/{c['n']}")
            al = np.concatenate([B.arr(b, f, e, "alpha") for e in sorted(B.R[b, f])])
            if not near(float(100 * np.mean((al >= 0.2) & (al < 0.8))), c["fuzzy_coverage"]):
                bad.append(f"{blk} {k} fuzzy_coverage")
            if (tp[k]["n"], tp[k]["placed"], tp[k]["stops"]) != (c["n"], c["placed"], c["stops"]):
                bad.append(f"{blk} {k}: throughput n/placed/stops {tp[k]['n'], tp[k]['placed'], tp[k]['stops']}")
    js, n6b = json.loads((rep / "test_b.json").read_text()), res["N6"]["test_b"]
    for b, v in js["report"]["nominal_gated"].items():
        if res["N2"]["test_b"][b]["nominal"]["opened"]["x"] != v["episodes"]:
            bad.append(f"test_b {b} nominal gated {res['N2']['test_b'][b]['nominal']['opened']['x']} vs {v['episodes']}")
    for p in POL:
        for f, v in js["report"]["jd8_on_vs_off90"][p].items():
            got = n6b[f"{p}/off90"][f]
            if got["pairs"] != v["pairs"] or not near(sub(got["jd8"], "first"), v["jd8_on"]) or not near(sub(got["jd8"], "second"), v["jd8_off90"]):
                bad.append(f"test_b jd8 {p}/off90 {f}")
        c4, got = js["policies"][p]["4_vs_gq90"], n6b[f"{p}/gq90"]["weak"]
        if got["pairs"] != c4["weak_pairs"] or not near(sub(got["jd8"], "first"), c4["jd8_on"]) or not near(sub(got["jd8"], "second"), c4["jd8_gq90"]):
            bad.append(f"test_b jd8 weak {p}/gq90")
        c2, got = js["policies"][p]["2_nominal"], n6b[f"{p}/c"]["nominal"]
        if got["pairs"] != c2["pairs_acc"] or not near(sub(got["acc_rms"], "first"), c2["acc_rms"]) or not near(sub(got["acc_rms"], "second"), c2["acc_rms_c"]):
            bad.append(f"test_b nominal acc {p}/c")
    for f in REC:
        if res["N5"]["test_b"][f]["n_off_stopped"] != js["cells"][f"off/{f}"]["stops"]:
            bad.append(f"test_b off stops {f}")
    return bad


def compute(root: Path) -> tuple:
    q_nom = np.load(P / "q_nom.npy")
    blocks = {k: Block(root, k, q_nom) for k in BLOCKS}
    res = {"plan": "thesis number plan", "N1": n1(root), "N1b": n1b(blocks["test_b"]),
           "N2": n2(blocks), "N4": n4(blocks), "N5": n5(blocks), "N6": n6(blocks), "N7": n7(blocks), "N8": n8(blocks), "N9": n9(root),
           "N10": n10(blocks), "N12": n12(blocks)}
    res["N11"] = n11(res, json.loads((P / "reports/test_b.json").read_text()))
    return res, check(blocks, res)


def n11(res: dict, tb: dict) -> dict:
    """Three-policy summaries (mean, min, max) of the per-policy numbers used in chapter 6 and the abstract."""
    pol, rep = tb["policies"], tb["report"]
    g = lambda fn: agg([fn(p) for p in POL])
    return {"source": "per-policy values from reports/test_b.json (policies, report) and from N1b, N4, N6, N7 of this file; order seed 1, 2, 3",
            "rsr_minus_failsafe": g(lambda p: pol[p]["3_vs_off"]["rsr"]["pooled"]["diff"]),
            "on_time_rsr_minus_failsafe": g(lambda p: pol[p]["3_vs_off"]["rsr_on_time"]["pooled"]["diff"]),
            "rsr_minus_raised_threshold": g(lambda p: rep["on_minus_off90"][p]["rsr"]["pooled"]["diff"]),
            "on_time_rsr_minus_raised_threshold": g(lambda p: rep["on_minus_off90"][p]["rsr_on_time"]["pooled"]["diff"]),
            "on_time_rsr_minus_rule": g(lambda p: pol[p]["4_vs_gq90"]["rsr_on_time"]["diff"]),
            "on_time_rsr_recoverable": g(lambda p: res["N4"]["test_b"]["pooled_recoverable"][p]["rsr_on_time"]["rate"]),
            "D_weak_policy": g(lambda p: pol[p]["4_vs_gq90"]["jd8_on"]),
            "D_weak_rule": pol[POL[0]]["4_vs_gq90"]["jd8_gq90"],
            "nominal_acc_ratio_to_no_intervention": g(lambda p: pol[p]["2_nominal"]["acc_rms"] / pol[p]["2_nominal"]["acc_rms_c"]),
            "acc_ratio_to_rule": {f: g(lambda p: res["N6"]["test_b"][f"{p}/gq90"][f]["acc_rms"]["ratio"]) for f in REC},
            "D_ratio_to_rule": {f: g(lambda p: res["N6"]["test_b"][f"{p}/gq90"][f]["jd8"]["ratio"]) for f in REC},
            "acc_ratio_to_no_intervention": {f: g(lambda p: res["N6"]["test_b"][f"{p}/c"][f]["acc_rms"]["ratio"]) for f in REC},
            "D_ratio_to_no_intervention": {f: g(lambda p: res["N6"]["test_b"][f"{p}/c"][f]["jd8"]["ratio"]) for f in REC},
            "fuzzy_coverage_recoverable_pct": g(lambda p: res["N7"]["test_b"][p]["pooled_recoverable_pct"]),
            "actor_p50_ms": g(lambda p: res["N1b"]["per_seed"][f"s{p[-1]}"]["p50"]),
            "actor_max_ms": g(lambda p: res["N1b"]["per_seed"][f"s{p[-1]}"]["max"])}


def selftest() -> None:
    assert nearest_rank(range(1, 101), 95) == 95 and nearest_rank(range(1, 101), 50) == 50 and nearest_rank(range(1, 101), 99) == 99
    assert nearest_rank([3.0], 95) == 3.0 and nearest_rank([1, 2, 3, 4], 50) == 2 and nearest_rank([1, 2, 3, 4], 99) == 4
    z = wil(0, 40)
    assert abs(z["lo"]) < 1e-12 and 0.08 < z["hi"] < 0.09, z  # 0/40: [0, 8.8 %]
    f = wil(40, 40)
    assert abs(f["hi"] - 1) < 1e-12 and 0.91 < f["lo"] < 0.92, f
    assert first_open(np.array([0.1, 0.25, 0.0])) == 2 and first_open(np.array([0.19, 0.1])) is None
    l = latency([2, None, 30, 25, 22], 20)
    assert (l["n"], l["median_steps"], l["n_before_onset"], l["median_ms"]) == (4, 3.5, 1, 28.0), l
    for a in (np.array([0.3, 0.1]), np.array([0.1, 0.2]), np.array([0.19])):
        assert gate_opened(a) == (first_open(a) is not None)
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        q = np.linspace(1.0, 0.0, 65)[:, None] * np.ones((65, 6))
        for b in DEV_BRANCHES:
            for f in DEV_FAULTS:
                d = root / "test_b" / b / f
                (d / "phase_train").mkdir(parents=True)
                rs = []
                for e in range(4):
                    stop = b == "on_s1" and e == 2
                    rs.append({"episode": e, "placed": 0 if stop else 1, "transit_timed_out": 0, "note": "abort_after_transit:x" if stop else "",
                               "transit_steps": 65, "residual_mag_mean": 0.0})
                    (d / "phase_train" / f"ep{e:04d}_phases.txt").write_text(" ".join(["TRANSIT"] * 65))
                    np.save(d / "phase_train" / f"ep{e:04d}_joints.npy", q + 0.01 * e)
                    np.save(d / "phase_train" / f"ep{e:04d}_alpha.npy", np.full(65, 0.3))
                (d / "outcomes.jsonl").write_text("\n".join(map(json.dumps, rs)))
        B = Block(root, "test_b", q)
        p = B.pairs("weak", "on_s1", "gq90")
        assert p["pairs"] == 2 and abs(p["jd8"]["ratio"] - 1) < 1e-12, p  # ep0 and the stopped ep2 dropped, same joints in both
        s = n5({"test_b": B})["test_b"]["weak"]
        assert s["n_off_stopped"] == 0 and s["n_E"] == 3, s
        assert n4({"test_b": B})["test_b"]["cells"]["on_s1/weak"]["stop_rate"]["x"] == 1
        r = n10({"test_b": B})["test_b"]["on_s1/weak"]
        assert (r["n"], r["n_gated"], r["n_not_gated"]) == (2, 2, 0), r
    a = agg([0.319, 0.525, 0.481])
    assert abs(a["mean"] - 0.4416666666666667) < 1e-12 and (a["min"], a["max"]) == (0.319, 0.525), a
    o = over([50.0, 100.0, 100.01, 200.0])
    assert (o["n_over"], o["n"], o["share"]) == (2, 4, 0.5), o  # 100.0 itself is not above the limit
    assert over([])["share"] is None
    print("thesis_numbers selftest OK (nearest-rank, Wilson at 0/n and n/n, first gate-open step, pairing drops ep0 and stopped episodes, "
          "three-policy mean/min/max, samples above 100 ms)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
        sys.exit(0)
    res, bad = compute(P / "results")
    if bad:
        print("MISMATCH, nothing written:\n" + "\n".join(bad))
        sys.exit(1)
    out, fig = P / "reports/thesis_numbers.json", P / "reports/figures/train_return.png"
    if out.exists() and os.environ.get("TN_REWRITE") != "1":
        print(json.dumps(res["N11"], indent=1))
        print("checks against test_b.json, test_a.json, throughput_*.json: 0 mismatches; reports/thesis_numbers.json exists, not written (TN_REWRITE=1 rewrites)")
        sys.exit(0)
    ts = f"{datetime.datetime.now():%Y%m%d_%H%M%S_%f}"
    old = [(f, P / "reports/old" / f"{f.name}.{ts}") for f in (out, fig) if f.exists()]
    if any(d.exists() for _, d in old):
        sys.exit(f"{[d.name for _, d in old if d.exists()]} exist in reports/old; nothing moved or written")
    (P / "reports/old").mkdir(exist_ok=True)
    for f, d in old:
        f.rename(d)
    res["N9"]["figure"] = plot_n9(res["N9"], fig)
    out.write_text(json.dumps(res, indent=1))
    print("wrote reports/thesis_numbers.json; checks against test_b.json, test_a.json, throughput_*.json: 0 mismatches")
