#!/usr/bin/env python3
"""F0, F1 (section 7), F1b (appendix A2), F1c (appendix A3), F2 (appendix A4), dev (appendix A6.4), test_b (A6.5) and test_a (A6.6) of the preregistration. ep0 and INVALID_SUPPLY are left out.

  score_f.py f0|f1 [results_root]   writes <root>/<phase>.json, exit 1 if the phase fails
  score_f.py f1b|f1c|f2 [results_root] writes <root>/<phase>.json, exit 0 once scored, whatever the decision
  score_f.py dev [results_root]       writes <root>/dev.json, exit 0 once scored; "halt" lists every A6.4 reason to stop
  score_f.py test_b [results_root]    writes <root>/test_b.json (appendix A6.5); criteria, Q1, Q2 and report are always scored, except when a cell has
                                      no .done or a fault has no episode valid in all 7 branches (then null); Q1 and Q2 are True, False or
                                      "inconclusive"; exit 1 when "valid" is false (any halt reason), 0 otherwise
  score_f.py test_a [results_root]    writes <root>/test_a.json (appendix A6.6), description only; exit 1 when "valid" is false, 0 otherwise
  score_f.py selftest               synthetic cells, no Webots
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
# folder the shipped logs were recorded in: their "policy ok" lines name checkpoints under it, so the policy check accepts it as well as P
RECORDED_ROOT = Path(os.environ.get("PW_RECORDED_ROOT", "/media/haitran/Data/1.Master/2.Exp/research_offline/2026-11-23_proposal_weak"))


def policy_ok(path, rel: str) -> bool:
    return Path(path).resolve() in ((P / rel).resolve(), (RECORDED_ROOT / rel).resolve())
W, KREF, NOISE, TOL = 300, 64, 0.00066, 0.003
LEVELS = ("0.5", "0.3", "0.15")
F1B_FAULTS, F1B_BRANCHES, MIN_S = ("jerky", "pause"), ("c", "off", "gm", "oracle6"), 5
F1C_BRANCHES, ACC_RATIO, DT = ("c", "off", "gm", "gq"), 1.5, 0.008
F2_FAULTS, F2_BRANCHES = ("nominal", "jerky", "pause", "speed"), ("c", "off", "off90", "gq90")
DEV_FAULTS, DEV_BRANCHES = ("nominal", "weak", "jerky", "pause", "vibration", "speed"), ("c", "off", "off90", "gq90", "on_s1", "on_s2", "on_s3")
A_BRANCHES = ("c", "off", "on_s1", "on_s2", "on_s3")


def rows(cell: Path) -> dict:
    out = [json.loads(l) for l in (cell / "outcomes.jsonl").read_text().splitlines() if l.strip()]
    return {r["episode"]: r for r in out if r["episode"] > 0 and not str(r.get("note", "")).startswith("INVALID_SUPPLY")}


def transit(cell: Path, ep: int, name: str) -> np.ndarray:
    stem = cell / "phase_train" / f"ep{ep:04d}"
    ph = np.array(Path(f"{stem}_phases.txt").read_text().split())
    return np.load(f"{stem}_{name}.npy")[ph == "TRANSIT"]


def jd8(q: np.ndarray, q_nom: np.ndarray) -> float:
    idx = np.arange(W)
    held = q[np.minimum(idx, len(q) - 1)]
    return float(np.linalg.norm(held - q_nom[np.minimum(idx, KREF)], axis=1).mean())


def gate_opened(alpha: np.ndarray, enter: float = 0.20, exit_: float = 0.12) -> bool:
    """Latch on the alpha the controller reads (one step behind the camera), as gate_open of alpha_offline_c4.py."""
    on = False
    for a in np.concatenate([[0.0], alpha]):
        on = (a >= enter) if not on else (a > exit_)
        if on:
            return True
    return False


def max_diff(a: Path, b: Path) -> dict:
    ra, rb = rows(a), rows(b)
    eps = sorted(set(ra) & set(rb))
    if not eps or set(ra) != set(rb):
        return {"pass": False, "why": f"episodes differ: {sorted(ra)} vs {sorted(rb)}"}
    per = {}
    for e in eps:
        qa, qb = transit(a, e, "joints"), transit(b, e, "joints")
        m = min(len(qa), len(qb))
        per[e] = float(np.abs(qa[:m] - qb[:m]).max())
    worst = max(per.values())
    return {"pass": worst <= TOL, "max_rad": worst, "episodes": len(eps)}


def score_f0(root: Path) -> dict:
    r = root / "f0"
    res = {"noseed_new_vs_rerun": max_diff(r / "ref_noseed", r / "new_noseed"),
           "seed11_new_vs_rerun": max_diff(r / "ref_s11", r / "new_s11"),
           "weak_s1_vs_nominal": max_diff(r / "new_s11", r / "weak1_s11")}
    res["pass"] = all(v["pass"] for v in res.values())
    return res


def rate(rs: dict, f) -> float:
    return sum(map(f, rs.values())) / len(rs) if rs else float("nan")


def stopped(r: dict) -> bool:
    return str(r.get("note", "")).startswith("abort_after_transit")


def on_time(r: dict) -> bool:
    return bool(r["placed"]) and not r["transit_timed_out"]


def score_f1(root: Path, q_nom: np.ndarray) -> dict:
    r = root / "f1"
    cell = {(b, s): rows(r / f"{b}_s{s}") for b in ("c", "off", "oracle") for s in LEVELS}
    mean_jd = lambda d, rs: float(np.mean([jd8(transit(d, e, "joints"), q_nom) for e in rs]))
    nom = rows(r / "c_nominal")
    impact = mean_jd(r / "c_s0.3", cell["c", "0.3"]) - mean_jd(r / "c_nominal", nom)
    gate = {s: rate({e: e for e in cell["c", s]}, lambda e: gate_opened(transit(r / f"c_s{s}", e, "alpha"))) for s in ("0.3", "0.15")}
    off_stop = {s: rate(cell["off", s], stopped) for s in LEVELS}
    gain = {s: rate(cell["oracle", s], on_time) - rate(cell["off", s], on_time) for s in LEVELS}
    cond = {"1_impact": impact > 10 * NOISE, "2_gate": all(v >= 0.90 for v in gate.values()),
            "3_cases": any(v >= 0.50 for v in off_stop.values()),
            "4_oracle": any(off_stop[s] >= 0.50 and gain[s] >= 0.30 for s in LEVELS)}
    return {"jd8_impact": impact, "impact_threshold": 10 * NOISE, "gate_open_c": gate, "off_stop": off_stop,
            "oracle_minus_off_on_time": gain, "valid_episodes": {f"{b}_s{s}": len(v) for (b, s), v in cell.items()},
            "conditions": cond, "pass": all(cond.values())}


def score_f1b(root: Path) -> dict:
    """Appendix A2, scoring rule. Counts are compared, not rates, so the 50 % boundary is exact."""
    res = {}
    for f in F1B_FAULTS:
        cell = {b: rows(root / "f1b" / f"{f}_{b}") for b in F1B_BRANCHES}
        E = sorted(set.intersection(*(set(v) for v in cell.values())))
        S = [e for e in E if stopped(cell["off"][e]) and on_time(cell["c"][e])]
        n_time = {b: sum(on_time(cell[b][e]) for e in E) for b in F1B_BRANCHES}
        saved = {m: sum(on_time(cell[m][e]) for e in S) for m in ("gm", "oracle6")}
        ok = {m: bool(S) and 2 * saved[m] >= len(S) and n_time[m] >= n_time["off"] for m in saved}
        result = "no_case" if len(S) < MIN_S else "rule" if ok["gm"] else "learn" if ok["oracle6"] else "none"
        res[f] = {"E": E, "S": S, "n_E": len(E), "n_S": len(S), "saved": saved,
                  "save_rate": {m: v / len(S) if S else None for m, v in saved.items()},
                  "on_time_E": {b: v / len(E) if E else None for b, v in n_time.items()}, "m_pass": ok, "result": result}
    got = {v["result"] for v in res.values()}
    return {**res, "decision": "train_candidate" if "learn" in got else "rule_sufficient" if "rule" in got else "close"}


def acc_rms(q: np.ndarray) -> float:
    """sqrt(mean_k ||q''_k||^2) over the TRANSIT frames, appendix A3."""
    a = (q[2:] - 2 * q[1:-1] + q[:-2]) / DT ** 2
    return float(np.sqrt(np.mean(np.sum(a ** 2, axis=1))))


def score_f1c(root: Path) -> dict:
    """Appendix A3, scoring rule. The result of a fault rests on gq; gm is reported for comparison."""
    res = {}
    for f in F1B_FAULTS:
        path = {b: root / "f1c" / f"{f}_{b}" for b in F1C_BRANCHES}
        cell = {b: rows(d) for b, d in path.items()}
        E = sorted(set.intersection(*(set(v) for v in cell.values())))
        S = [e for e in E if stopped(cell["off"][e]) and on_time(cell["c"][e])]
        n_time = {b: sum(on_time(cell[b][e]) for e in E) for b in F1C_BRANCHES}
        saved, acc, cond = {}, {}, {}
        for m in ("gm", "gq"):
            saved[m] = sum(on_time(cell[m][e]) for e in S)
            eps = [e for e in E if not stopped(cell[m][e]) and not stopped(cell["c"][e])]
            am = float(np.mean([acc_rms(transit(path[m], e, "joints")) for e in eps])) if eps else None
            ac = float(np.mean([acc_rms(transit(path["c"], e, "joints")) for e in eps])) if eps else None
            acc[m] = {"episodes": eps, "M": am, "c": ac, "ratio": am / ac if eps and ac else None}
            cond[m] = {"1_save": bool(S) and 2 * saved[m] >= len(S), "2_on_time_E": n_time[m] >= n_time["off"],
                       "3_acc": bool(eps and ac) and am <= ACC_RATIO * ac}
        ok = {m: all(c.values()) for m, c in cond.items()}
        result = "no_case" if len(S) < MIN_S else "rule" if ok["gq"] else "open"
        res[f] = {"E": E, "S": S, "n_E": len(E), "n_S": len(S), "saved": saved,
                  "save_rate": {m: v / len(S) if S else None for m, v in saved.items()},
                  "on_time_E": {b: v / len(E) if E else None for b, v in n_time.items()},
                  "acc_rms": acc, "conditions": cond, "m_pass": ok, "result": result}
    got = {v["result"] for v in res.values()}
    return {**res, "decision": "train_candidate" if "open" in got else "rule_sufficient" if "rule" in got else "close"}


def score_f2(root: Path, q_nom: np.ndarray) -> dict:
    """Appendix A4, scoring rule. Rates are compared as integers so that the boundaries are exact."""
    path = {f: {b: root / "f2" / f"{f}_{b}" for b in F2_BRANCHES} for f in F2_FAULTS}
    cell = {f: {b: rows(d) for b, d in path[f].items()} for f in F2_FAULTS}
    E = {f: sorted(set.intersection(*(set(v) for v in cell[f].values()))) for f in F2_FAULTS}
    n_time = {f: {b: sum(on_time(cell[f][b][e]) for e in E[f]) for b in F2_BRANCHES} for f in F2_FAULTS}
    n_stop = {f: {b: sum(stopped(cell[f][b][e]) for e in E[f]) for b in F2_BRANCHES} for f in F2_FAULTS}
    S = {f: [e for e in E[f] if stopped(cell[f]["off"][e]) and on_time(cell[f]["c"][e])] for f in ("jerky", "pause")}
    U = [e for e in E["speed"] if not on_time(cell["speed"]["c"][e])]
    stop_on_U = {b: sum(stopped(cell["speed"][b][e]) for e in U) for b in ("off90", "gq90")}
    faults = {f: {"E": E[f], "n_E": len(E[f]), "on_time": n_time[f], "stops": n_stop[f],
                  "on_time_rate": {b: v / len(E[f]) if E[f] else None for b, v in n_time[f].items()}} for f in F2_FAULTS}
    for f, s in S.items():
        faults[f].update(S=s, n_S=len(s))
    faults["speed"].update(U=U, n_U=len(U), stops_on_U=stop_on_U)

    r3 = {}
    for f, s in S.items():
        saved = sum(on_time(cell[f]["off90"][e]) for e in s)
        r3[f] = {"n_S": len(s), "saved": saved, "pass": len(s) >= MIN_S and 2 * saved >= len(s) and n_time[f]["off90"] >= n_time[f]["off"]}
    r1 = len(U) >= MIN_S and 10 * stop_on_U["off90"] >= 9 * len(U)
    r2 = n_stop["nominal"]["off90"] == 0
    if len(U) < MIN_S or any(len(s) < MIN_S for s in S.values()):
        stop_rule = "inconclusive"
    else:
        stop_rule = "valid" if r1 and r2 and all(v["pass"] for v in r3.values()) else "invalid"
    out = {"faults": faults, "R": {"R1": r1, "R2": r2, "R3": r3}, "stop_rule": stop_rule, "G": None}
    if stop_rule != "valid":
        return {**out, "decision": "keep_060"}

    g0 = {"no_nominal_stop": n_stop["nominal"]["gq90"] == 0, "nominal_on_time": n_time["nominal"]["gq90"] >= n_time["nominal"]["off90"],
          "stops_U": 10 * stop_on_U["gq90"] >= 9 * len(U)}
    G = {"G0": {**g0, "pass": all(g0.values())}}
    for f in S:
        q = lambda b, e: transit(path[f][b], e, "joints")
        ea = [e for e in E[f] if not stopped(cell[f]["gq90"][e]) and not stopped(cell[f]["c"][e])]
        ej = [e for e in E[f] if not stopped(cell[f]["gq90"][e]) and not stopped(cell[f]["off90"][e])]
        ag, ac = (float(np.mean([acc_rms(q(b, e)) for e in ea])) if ea else None for b in ("gq90", "c"))
        jg, jo = (float(np.mean([jd8(q(b, e), q_nom) for e in ej])) if ej else None for b in ("gq90", "off90"))
        g = {"G1": n_time[f]["gq90"] >= n_time[f]["off90"], "G2": bool(ea and ac) and ag <= ACC_RATIO * ac,
             "G3": bool(ej and jo) and 10 * jg <= 9 * jo}
        G[f] = {**g, "acc_rms": {"episodes": ea, "gq90": ag, "c": ac, "ratio": ag / ac if ea and ac else None},
                "jd8": {"episodes": ej, "gq90": jg, "off90": jo, "ratio": jg / jo if ej and jo else None}, "pass": all(g.values())}
    done = G["G0"]["pass"] and G["jerky"]["pass"] and G["pause"]["pass"]
    return {**out, "G": G, "decision": "rule_sufficient" if done else "train_candidate"}


def _scan(root: Path, phase: str, branches: tuple, faults: tuple, q_nom: np.ndarray, gate_required: bool = True):
    """Per branch x fault numbers and the reasons to halt (cell check, can gate, Traceback, NaN, mode and policy lines), shared by dev, test_b and test_a."""
    def first_json(path: Path):
        """First line of can_check.jsonl that is a gate row (dict with pass and knocked), or None."""
        for l in path.read_text().splitlines() if path.exists() else []:
            try:
                g = json.loads(l)
            except ValueError:
                continue
            if isinstance(g, dict) and {"pass", "knocked"} <= g.keys():
                return g
        return None

    halt, cells, knocked, R, A = [], {}, dict.fromkeys(branches, 0), {}, {}
    for b in branches:
        for f in faults:
            d, k = root / phase / b / f, f"{b}/{f}"
            gate = first_json(d / "can_check.jsonl")
            knocked[b] += len(gate["knocked"]) if gate else 0
            if not (d / ".done").exists():
                halt.append(f"{k}: no .done (cell check or can gate failed, or not run)")
                continue
            if gate is None:
                if gate_required:
                    halt.append(f"{k}: can_check.jsonl missing, empty or without a JSON line")
            elif not gate["pass"]:
                halt.append(f"{k}: can gate failed")  # a cell finished by hand can carry .done after a failed gate
            R[b, f] = r = rows(d)
            q = [transit(d, e, "joints") for e in sorted(r) if not stopped(r[e])]
            long = [v for v in q if len(v) >= 3]
            jd = [jd8(v, q_nom) for v in long]
            ac = [acc_rms(v) for v in long]
            A[b, f] = {e: transit(d, e, "alpha") for e in sorted(r)}
            al = np.concatenate(list(A[b, f].values())) if r else np.zeros(0)
            cells[k] = c = {"n": len(r), "placed": sum(bool(x["placed"]) for x in r.values()), "on_time": sum(on_time(x) for x in r.values()),
                            "stops": sum(stopped(x) for x in r.values()), "timeouts": sum(bool(x["placed"]) and bool(x["transit_timed_out"]) for x in r.values()),
                            "fuzzy_coverage": float(100 * np.mean((al >= 0.2) & (al < 0.8))) if len(al) else None,
                            "short_transit_skipped": len(q) - len(long),
                            "jd8_median": float(np.median(jd)) if jd else None, "jd8_mean": float(np.mean(jd)) if jd else None,
                            "acc_rms": float(np.mean(ac)) if ac else None,
                            "knocked": len(gate["knocked"]) if gate else None, "gate": gate["pass"] if gate else None}
            for m in ("jd8_median", "jd8_mean", "acc_rms"):
                if c[m] is not None and not np.isfinite(c[m]):
                    c[m] = None
                    halt.append(f"{k}: {m} not finite")
            log = (d / "anomaly_run.log").read_text()
            if "Traceback" in log or re.search(r"\bnan\b", log, re.I):
                halt.append(f"{k}: Traceback or NaN in log")
            mode = {"gq90": "[Cam45-PW] mode=gq train=0"}.get(b, "[Cam45-PW] mode=sac train=0" if b.startswith("on_") else None)
            if mode and mode not in log:
                halt.append(f"{k}: mode line {mode!r} missing")
            ok = re.findall(r"^\[Cam45-PW\] policy ok (.*)$", log, re.M)
            if b.startswith("on_"):
                want = (P / f"results/train/sac_{b[3:]}.pt").resolve()
                if not ok or not all(policy_ok(x.strip(), f"results/train/sac_{b[3:]}.pt") for x in ok):
                    halt.append(f"{k}: '[Cam45-PW] policy ok' lines must all load {want} (got {ok})")
            elif b in ("c", "off", "off90"):
                if ok:
                    halt.append(f"{k}: baseline branch loads a policy ({ok})")
                bad = [m for m in re.findall(r"^\[Cam45-PW\] mode=(\S*)", log, re.M) if m != "none"]
                if bad:
                    halt.append(f"{k}: baseline branch has mode={bad}")
    return cells, knocked, R, A, halt


def score_dev(root: Path, q_nom: np.ndarray) -> dict:
    """Appendix A6.4: per branch x fault numbers and the reasons to halt before seed 71. No efficiency criterion."""
    cells, knocked, R, _, halt = _scan(root, "dev", DEV_BRANCHES, DEV_FAULTS, q_nom)
    U = None
    if all((b, "speed") in R for b in DEV_BRANCHES):
        E = sorted(set.intersection(*(set(R[b, "speed"]) for b in DEV_BRANCHES)))
        U = [e for e in E if not on_time(R["c", "speed"][e])]
    pol = {}
    for b in (x for x in DEV_BRANCHES if x.startswith("on_")):
        nom = cells[f"{b}/nominal"]["stops"] if (b, "nominal") in R else None
        su = sum(stopped(R[b, "speed"][e]) for e in U) if U is not None and (b, "speed") in R else None
        sp = None if su is None else "inconclusive" if len(U) < MIN_S else "pass" if 10 * su >= 9 * len(U) else "fail"
        pol[b] = {"nominal_stops": nom, "stops_on_U": su, "speed": sp}
        if nom is not None and nom > 2:
            halt.append(f"{b}: stops on {nom} nominal episodes (> 2)")
        if sp == "fail":
            halt.append(f"{b}: stops on {su} of |U| = {len(U)} speed episodes (< 90 %)")
    return {"cells": cells, "knocked": knocked, "U": U, "n_U": None if U is None else len(U), "policies": pol, "halt": halt}


def wilson(x: int, n: int, z: float = 1.959963984540054) -> tuple:
    p = x / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    return m - h, m + h


def newcombe(x1: int, n1: int, x2: int, n2: int) -> dict:
    """p1 - p2 with the Newcombe (1998, method 10) hybrid score 95 % interval, independent proportions."""
    p1, p2 = x1 / n1, x2 / n2
    (l1, u1), (l2, u2) = wilson(x1, n1), wilson(x2, n2)
    d = p1 - p2
    return {"x1": x1, "n1": n1, "x2": x2, "n2": n2, "diff": float(d), "lo": float(d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)),
            "hi": float(d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))}


def wilcoxon_less(x: np.ndarray, y: np.ndarray):
    """One-sided paired Wilcoxon, x < y. None when there is no pair or every difference is 0."""
    from scipy.stats import wilcoxon
    return float(wilcoxon(x, y, alternative="less").pvalue) if len(x) and np.any(x != y) else None


def score_test_b(root: Path, q_nom: np.ndarray) -> dict:
    """Appendix A6.5, block B. Each criterion needs 2 of the 3 policies. Any halt reason from _scan sets "valid": false; the scores are still
    given, except when a cell has no .done (no rows to score), then criteria, Q1, Q2 and report are null."""
    cells, knocked, R, A, halt = _scan(root, "test_b", DEV_BRANCHES, DEV_FAULTS, q_nom)
    out = {"cells": cells, "knocked": knocked, "halt": halt, "valid": not halt}
    if len(R) < len(DEV_BRANCHES) * len(DEV_FAULTS):
        return {**out, "E": None, "U": None, "n_U": None, "policies": None, "criteria": None, "Q1": None, "Q2": None, "report": None}
    E = {f: sorted(set.intersection(*(set(R[b, f]) for b in DEV_BRANCHES))) for f in DEV_FAULTS}
    if not all(E.values()):
        halt += [f"{f}: no episode valid in all 7 branches" for f, v in E.items() if not v]
        return {**out, "valid": False, "E": {f: len(v) for f, v in E.items()}, "U": None, "n_U": None, "policies": None, "criteria": None, "Q1": None, "Q2": None, "report": None}
    REC, POL = ("weak", "jerky", "pause", "vibration"), DEV_BRANCHES[4:]
    q = lambda b, f, e: transit(root / "test_b" / b / f, e, "joints")
    pool = lambda b, fn, fs=REC: (sum(fn(R[b, f][e]) for f in fs for e in E[f]), sum(len(E[f]) for f in fs))
    placed = lambda r: bool(r["placed"])

    def diff(b1: str, b2: str) -> dict:  # RSR and RSR on time of b1 minus b2 on E: pooled over the recoverable faults, and per fault
        return {k: {"pooled": newcombe(*pool(b1, fn), *pool(b2, fn)), "per_fault": {f: newcombe(*pool(b1, fn, (f,)), *pool(b2, fn, (f,))) for f in REC}}
                for k, fn in (("rsr", placed), ("rsr_on_time", on_time))}

    def paired(f: str, b1: str, b2: str, fn) -> tuple:
        """fn(q) of both branches on the episodes valid in these two branches (not E), stopped in neither, >= 3 TRANSIT frames in both."""
        ok = [e for e in sorted(set(R[b1, f]) & set(R[b2, f])) if not stopped(R[b1, f][e]) and not stopped(R[b2, f][e])]
        qs = {e: (q(b1, f, e), q(b2, f, e)) for e in ok}
        keep = [e for e in ok if min(map(len, qs[e])) >= 3]
        return np.array([fn(qs[e][0]) for e in keep]), np.array([fn(qs[e][1]) for e in keep]), len(ok) - len(keep)

    jd = lambda v: jd8(v, q_nom)
    mean = lambda x: float(np.mean(x)) if len(x) else None
    U = [e for e in E["speed"] if not on_time(R["c", "speed"][e])]
    pol = {}
    for b in POL:
        su = sum(stopped(R[b, "speed"][e]) for e in U)
        c1 = "inconclusive" if len(U) < MIN_S else bool(10 * su >= 9 * len(U))
        En = E["nominal"]
        nt, ns = sum(on_time(R[b, "nominal"][e]) for e in En), sum(stopped(R[b, "nominal"][e]) for e in En)
        ab, ac, short_n = paired("nominal", b, "c", acc_rms)
        c2 = bool(100 * nt >= 95 * len(En) and 100 * ns <= 5 * len(En) and len(ab) and np.mean(ab) <= ACC_RATIO * np.mean(ac))
        q1 = diff(b, "off")
        c3 = bool(all(q1[k]["pooled"]["lo"] > 0 for k in q1))
        jo, jg, short_w = paired("weak", b, "gq90", jd)
        p = wilcoxon_less(jo, jg)
        q2 = diff(b, "gq90")["rsr_on_time"]["pooled"]
        c4 = bool(p is not None and p < 0.05 and q2["lo"] > -0.10)
        pol[b] = {"1_speed": {"stops_on_U": su, "n_U": len(U), "pass": c1},
                  "2_nominal": {"on_time": nt, "stops": ns, "n": len(En), "pairs_acc": len(ab), "short_transit_skipped": short_n, "acc_rms": mean(ab), "acc_rms_c": mean(ac), "pass": c2},
                  "3_vs_off": {**q1, "pass": c3},
                  "4_vs_gq90": {"weak_pairs": len(jo), "short_transit_skipped": short_w, "jd8_on": mean(jo), "jd8_gq90": mean(jg), "wilcoxon_p": p, "rsr_on_time": q2, "pass": c4}}
    two = lambda k: sum(v[k]["pass"] is True for v in pol.values()) >= 2
    crit = {k: two(k) for k in ("1_speed", "2_nominal", "3_vs_off", "4_vs_gq90")}
    if any(v["1_speed"]["pass"] == "inconclusive" for v in pol.values()):
        crit["1_speed"] = "inconclusive"
    c1 = crit["1_speed"]  # True, False or "inconclusive"; a failed part makes Q1/Q2 False whatever c1 is
    q1ok = False if c1 is False or not crit["2_nominal"] or not crit["3_vs_off"] else "inconclusive" if c1 == "inconclusive" else True
    q2ok = False if q1ok is False or not crit["4_vs_gq90"] else q1ok
    report = {"off90_minus_off": diff("off90", "off"), "on_minus_off90": {b: diff(b, "off90") for b in POL},
              "jd8_on_vs_off90": {b: {f: dict(zip(("pairs", "short_transit_skipped", "jd8_on", "jd8_off90"), (len(x), s, mean(x), mean(y))))
                                      for f in DEV_FAULTS for x, y, s in [paired(f, b, "off90", jd)]} for b in POL},
              "stops": {b: {f: cells[f"{b}/{f}"]["stops"] for f in DEV_FAULTS} for b in DEV_BRANCHES},
              "nominal_gated": {b: {"episodes": sum(gate_opened(a) for a in A[b, "nominal"].values()), "n": len(R[b, "nominal"])} for b in DEV_BRANCHES}}
    return {**out, "E": {f: len(v) for f, v in E.items()}, "U": U, "n_U": len(U), "policies": pol, "criteria": crit, "Q1": q1ok, "Q2": q2ok, "report": report}


A_NO_GATE = "n/a (eval_pw uses conveyor_supervisor, no TRACE)"


def score_test_a(root: Path, q_nom: np.ndarray) -> dict:
    """Appendix A6.6, block A: description only, no criterion. eval_pw runs the rerun conveyor_supervisor, which prints no TRACE line, so the
    runner writes no can gate row for these unseeded cells: knocked is A_NO_GATE, not 0. A gate row, if present, is still checked."""
    cells, _, _, _, halt = _scan(root, "test_a", A_BRANCHES, DEV_FAULTS, q_nom, gate_required=False)
    for c in cells.values():
        c.update(rsr=c["placed"] / c["n"] if c["n"] else None, rsr_on_time=c["on_time"] / c["n"] if c["n"] else None, stop_rate=c["stops"] / c["n"] if c["n"] else None)
        if c["gate"] is None:
            c["knocked"] = A_NO_GATE
    gated = {b: [c["knocked"] for k, c in cells.items() if k.startswith(f"{b}/") and c["gate"] is not None] for b in A_BRANCHES}  # cells only hold .done cells
    knocked = {b: sum(v) if v else A_NO_GATE for b, v in gated.items()}
    return {"cells": cells, "knocked": knocked, "gate_rows": sum(c["gate"] is not None for c in cells.values()), "halt": halt, "valid": not halt}


def _fake(cell: Path, q: np.ndarray, alpha: float, n=10, **row) -> None:
    (cell / "phase_train").mkdir(parents=True)
    out = []
    for e in range(n + 1):
        stem = cell / "phase_train" / f"ep{e:04d}"
        np.save(f"{stem}_joints.npy", np.vstack([q[:1], q]))
        np.save(f"{stem}_alpha.npy", np.full(len(q) + 1, alpha, np.float32))
        Path(f"{stem}_phases.txt").write_text(" ".join(["HOME"] + ["TRANSIT"] * len(q)))
        out.append(json.dumps({"episode": e, "placed": 1, "transit_timed_out": 0, "note": "", **row}))
    (cell / "outcomes.jsonl").write_text("\n".join(out) + "\n")


def _f1_set(root: Path, q_nom: np.ndarray, lag: float, a: float, off_note: str, oracle_placed: int) -> None:
    f = root / "f1"
    _fake(f / "c_nominal", q_nom, 0.0)
    for s in LEVELS:
        _fake(f / f"c_s{s}", q_nom + lag, a)
        _fake(f / f"off_s{s}", q_nom + lag, a, placed=0, note=off_note)
        _fake(f / f"oracle_s{s}", q_nom, a, placed=oracle_placed)


def _f1b_cells(root: Path, fault: str, **branches) -> None:
    """One letter per episode from ep1: P on time, L placed late, S stopped, X not placed, I INVALID_SUPPLY."""
    kinds = {"P": (1, 0, ""), "L": (1, 1, ""), "S": (0, 0, "abort_after_transit:baseline_failsafe"), "X": (0, 1, ""),
             "I": (0, 0, "INVALID_SUPPLY:test")}
    for b, eps in branches.items():
        (root / "f1b" / f"{fault}_{b}").mkdir(parents=True)
        out = [{"episode": 0, "placed": 1, "transit_timed_out": 0, "note": ""}]
        out += [{"episode": i, "placed": kinds[k][0], "transit_timed_out": kinds[k][1], "note": kinds[k][2]} for i, k in enumerate(eps, 1)]
        (root / "f1b" / f"{fault}_{b}" / "outcomes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))


def _f1b_selftest(t: str) -> None:
    S4, S5, S6 = "SSSSPPPPPP", "SSSSSPPPPP", "SSSSSSPPPP"
    c = "P" * 10
    # name: off, gm, oracle6, expected result, |S|
    cases = {"s4_no_case": (S4, c, c, "no_case", 4), "s5_rule": (S5, c, c, "rule", 5), "s5_two_of_five": (S5, "PPSSSPPPPP", c, "learn", 5),
             "half_rule": (S6, "PPPSSSPPPP", c, "rule", 6), "below_half_learn": (S6, "PPSSSSPPPP", "PPPSSSPPPP", "learn", 6),
             "both_below_none": (S6, "PPSSSSPPPP", "PSSSSSPPPP", "none", 6),
             "m_saves_but_low_on_E": (S6, "PPPSSSXXXX", "PPPSSSXXXX", "none", 6),
             "gm_low_on_E_oracle_ok": (S6, "PPPSSSXXXX", "PPPSSSPPPP", "learn", 6),
             "equal_on_E": (S6, "PPPSSSPPPP", c, "rule", 6)}
    for name, (off, gm, or6, want, n_s) in cases.items():
        d = Path(t) / "b" / name
        _f1b_cells(d, "jerky", c=c, off=off, gm=gm, oracle6=or6)
        _f1b_cells(d, "pause", c=c, off=c, gm=c, oracle6=c)
        res = score_f1b(d)
        assert (res["jerky"]["result"], res["jerky"]["n_S"]) == (want, n_s), (name, res["jerky"])
        assert res["pause"]["result"] == "no_case"
    d = Path(t) / "b" / "excluded"  # an episode invalid in one branch leaves E and S
    _f1b_cells(d, "jerky", c="I" + c[1:], off=S6, gm=c, oracle6=c)
    _f1b_cells(d, "pause", c=c, off=c, gm=c, oracle6=c)
    res = score_f1b(d)["jerky"]
    assert res["n_E"] == 9 and res["n_S"] == 5 and 1 not in res["E"] and res["result"] == "rule", res
    d = Path(t) / "b" / "c_late"  # c must place on time for the episode to enter S
    _f1b_cells(d, "jerky", c="LLLL" + c[4:], off=S6, gm=c, oracle6=c)
    _f1b_cells(d, "pause", c=c, off=c, gm=c, oracle6=c)
    assert score_f1b(d)["jerky"]["n_S"] == 2
    learn, rule, none = (S6, "PSSSSSPPPP", c), (S6, c, c), (S6, "PSSSSSPPPP", "PSSSSSPPPP")
    no_case = (c, c, c)
    for name, jerky, pause, want in (("d1", learn, rule, "train_candidate"), ("d2", none, learn, "train_candidate"), ("d3", rule, none, "rule_sufficient"),
                                     ("d4", no_case, rule, "rule_sufficient"), ("d5", none, no_case, "close"), ("d6", no_case, no_case, "close")):
        d = Path(t) / "b" / name
        for f, (off, gm, or6) in (("jerky", jerky), ("pause", pause)):
            _f1b_cells(d, f, c=c, off=off, gm=gm, oracle6=or6)
        assert score_f1b(d)["decision"] == want, name
    r = subprocess.run([sys.executable, __file__, "f1b", str(Path(t) / "b" / "d5")], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads((Path(t) / "b" / "d5" / "f1b.json").read_text())["decision"] == "close", r.stderr


def _f1c_cells(root: Path, fault: str, acc: dict, **branches) -> None:
    """Letters as _f1b_cells. Joints have constant ||q''|| = acc[branch] (default 100), or one value per episode from ep1."""
    _f1b_cells(root, fault, **branches)
    (root / "f1c").mkdir(exist_ok=True)
    for b, eps in branches.items():
        cell = (root / "f1b" / f"{fault}_{b}").rename(root / "f1c" / f"{fault}_{b}")
        (cell / "phase_train").mkdir()
        v = acc.get(b, 100.0)
        for e in range(len(eps) + 1):
            a = v if not isinstance(v, list) else v[max(e - 1, 0)]
            q = np.zeros((5, 6))
            q[:, 0] = a * DT ** 2 / 2 * np.arange(5) ** 2
            np.save(cell / "phase_train" / f"ep{e:04d}_joints.npy", q)
            (cell / "phase_train" / f"ep{e:04d}_phases.txt").write_text(" ".join(["TRANSIT"] * 5))


def _f1c_selftest(t: str) -> None:
    k = np.arange(20)[:, None]
    q = np.hstack([3 * DT ** 2 / 2 * k ** 2, 4 * DT ** 2 / 2 * k ** 2, np.zeros((20, 4))])
    assert np.isclose(acc_rms(q), 5.0)
    assert np.isclose(acc_rms(np.array([[0.0] * 6, [1.0] * 6, [0.0] * 6])), 2 * np.sqrt(6) / DT ** 2)
    S4, S5, S6, c = "SSSSPPPPPP", "SSSSSPPPPP", "SSSSSSPPPP", "P" * 10
    half, low = "PPPSSSPPPP", "PPSSSSPPPP"
    # name: off, gm, gq, acc, expected result, |S|
    cases = {"s4": (S4, c, c, {}, "no_case", 4), "s5": (S5, c, c, {}, "rule", 5), "half": (S6, c, half, {}, "rule", 6),
             "below_half": (S6, c, low, {}, "open", 6), "acc_at_limit": (S6, c, c, {"gq": 150.0}, "rule", 6),
             "acc_above": (S6, c, c, {"gq": 151.0}, "open", 6), "gq_stops_all": (S6, c, "S" * 10, {}, "open", 6),
             "low_on_E": (S6, c, "PPPSSSXXXX", {}, "open", 6), "gm_ok_gq_not": (S6, c, low, {}, "open", 6),
             "gq_ok_gm_not": (S6, low, c, {}, "rule", 6),
             "stopped_not_in_acc": (S6, c, "SPPPPPPPPP", {"gq": [9999.0] + [100.0] * 9}, "rule", 6)}
    real = globals()["acc_rms"]
    globals()["acc_rms"] = lambda x: round(real(x), 6)  # exact 1.5 boundary
    try:
        for name, (off, gm, gq, acc, want, n_s) in cases.items():
            d = Path(t) / "c" / name
            _f1c_cells(d, "jerky", acc, c=c, off=off, gm=gm, gq=gq)
            _f1c_cells(d, "pause", {}, c=c, off=c, gm=c, gq=c)
            res = score_f1c(d)
            assert (res["jerky"]["result"], res["jerky"]["n_S"]) == (want, n_s), (name, res["jerky"])
            assert res["pause"]["result"] == "no_case", name
            if name == "acc_at_limit":
                assert res["jerky"]["acc_rms"]["gq"]["ratio"] == 1.5 and res["jerky"]["conditions"]["gq"]["3_acc"]
            if name == "acc_above":
                assert not res["jerky"]["conditions"]["gq"]["3_acc"] and res["jerky"]["conditions"]["gq"]["1_save"]
            if name == "gq_stops_all":
                assert res["jerky"]["acc_rms"]["gq"]["M"] is None and not res["jerky"]["conditions"]["gq"]["3_acc"]
            if name == "low_on_E":
                g = res["jerky"]["conditions"]["gq"]
                assert g["1_save"] and not g["2_on_time_E"] and g["3_acc"]
            if name == "gm_ok_gq_not":
                assert res["jerky"]["m_pass"] == {"gm": True, "gq": False}
            if name == "gq_ok_gm_not":
                assert res["jerky"]["m_pass"] == {"gm": False, "gq": True}
    finally:
        globals()["acc_rms"] = real
    rule, opn, none = (S6, c, c), (S6, c, low), (c, c, c)
    for name, jerky, pause, want in (("d1", opn, rule, "train_candidate"), ("d2", none, opn, "train_candidate"), ("d3", rule, rule, "rule_sufficient"),
                                     ("d4", none, rule, "rule_sufficient"), ("d5", none, none, "close")):
        d = Path(t) / "c" / name
        for f, (off, gm, gq) in (("jerky", jerky), ("pause", pause)):
            _f1c_cells(d, f, {}, c=c, off=off, gm=gm, gq=gq)
        assert score_f1c(d)["decision"] == want, name
        r = subprocess.run([sys.executable, __file__, "f1c", str(d)], capture_output=True, text=True)
        assert r.returncode == 0 and json.loads((d / "f1c.json").read_text())["decision"] == want, (name, r.stderr)


def _f2_cells(root: Path, letters: dict, vals: dict) -> None:
    """letters[(fault, branch)] as _f1b_cells. Joints carry vals[(fault, branch)] = (acc_rms, jd8), read back by the patched metrics."""
    (root / "f2").mkdir(parents=True)
    for (f, b), eps in letters.items():
        _f1b_cells(root, f, **{b: eps})
        cell = (root / "f1b" / f"{f}_{b}").rename(root / "f2" / f"{f}_{b}")
        (cell / "phase_train").mkdir()
        q = np.zeros((3, 6))
        q[:, :2] = vals.get((f, b), (100.0, 9.0 if b == "gq90" else 10.0))
        for e in range(len(eps) + 1):
            np.save(cell / "phase_train" / f"ep{e:04d}_joints.npy", q)
            (cell / "phase_train" / f"ep{e:04d}_phases.txt").write_text("TRANSIT TRANSIT TRANSIT")


def _f2_selftest(t: str) -> None:
    c, S6 = "P" * 10, "SSSSSSPPPP"
    base = {("nominal", b): c for b in F2_BRANCHES}
    for f in ("jerky", "pause"):
        base.update({(f, "c"): c, (f, "off"): S6, (f, "off90"): c, (f, "gq90"): c})
    base.update({("speed", "c"): "L" * 10, ("speed", "off"): "S" * 10, ("speed", "off90"): "S" * 10, ("speed", "gq90"): "S" * 10})
    J, P_, N, U = "jerky", "pause", "nominal", "speed"
    # name: letter changes, value changes, stop_rule, decision, check of the result
    cases = {
        "all_pass": ({}, {}, "valid", "rule_sufficient", None),
        "U4": ({(U, "c"): "LLLLPPPPPP"}, {}, "inconclusive", "keep_060", lambda r: r["faults"]["speed"]["n_U"] == 4 and r["G"] is None),
        "U5": ({(U, "c"): "LLLLLPPPPP"}, {}, "valid", "rule_sufficient", lambda r: r["faults"]["speed"]["n_U"] == 5),
        "S4": ({(J, "off"): "SSSSPPPPPP"}, {}, "inconclusive", "keep_060", lambda r: r["faults"]["jerky"]["n_S"] == 4),
        "S5": ({(P_, "off"): "SSSSSPPPPP"}, {}, "valid", "rule_sufficient", lambda r: r["faults"]["pause"]["n_S"] == 5),
        "stop_90": ({(U, "off90"): "SSSSSSSSSX"}, {}, "valid", "rule_sufficient", lambda r: r["R"]["R1"]),
        "stop_below_90": ({(U, "off90"): "SSSSSSSSXX"}, {}, "invalid", "keep_060", lambda r: not r["R"]["R1"] and r["G"] is None),
        "save_50": ({(J, "off90"): "PPPSSSPPPP"}, {}, "valid", "rule_sufficient", lambda r: r["R"]["R3"]["jerky"]["saved"] == 3),
        "save_below_50": ({(J, "off90"): "PPSSSSPPPP"}, {}, "invalid", "keep_060", lambda r: not r["R"]["R3"]["jerky"]["pass"]),
        "R3_low_on_E": ({(P_, "off90"): "PPPSSSXXXX"}, {}, "invalid", "keep_060", lambda r: r["R"]["R3"]["pause"]["saved"] == 3 and not r["R"]["R3"]["pause"]["pass"]),
        "R2_one_stop": ({(N, "off90"): "SPPPPPPPPP"}, {}, "invalid", "keep_060", lambda r: not r["R"]["R2"]),
        "G0_nominal_stop": ({(N, "gq90"): "SPPPPPPPPP"}, {}, "valid", "train_candidate", lambda r: not r["G"]["G0"]["no_nominal_stop"] and r["G"]["G0"]["stops_U"]),
        "G0_nominal_time": ({(N, "gq90"): "LPPPPPPPPP"}, {}, "valid", "train_candidate", lambda r: r["G"]["G0"]["no_nominal_stop"] and not r["G"]["G0"]["nominal_on_time"]),
        "G0_U": ({(U, "gq90"): "SSSSSSSSXX"}, {}, "valid", "train_candidate", lambda r: r["G"]["G0"]["nominal_on_time"] and not r["G"]["G0"]["stops_U"]),
        "acc_at_limit": ({}, {(J, "gq90"): (150.0, 9.0)}, "valid", "rule_sufficient", lambda r: r["G"]["jerky"]["acc_rms"]["ratio"] == 1.5 and r["G"]["jerky"]["G2"]),
        "acc_above": ({}, {(J, "gq90"): (151.0, 9.0)}, "valid", "train_candidate", lambda r: not r["G"]["jerky"]["G2"]),
        "jd_at_limit": ({}, {}, "valid", "rule_sufficient", lambda r: r["G"]["jerky"]["jd8"]["ratio"] == 0.9 and r["G"]["jerky"]["G3"]),
        "jd_above": ({}, {(P_, "gq90"): (100.0, 9.1)}, "valid", "train_candidate", lambda r: not r["G"]["pause"]["G3"]),
        "G1_low": ({(J, "gq90"): "PPPPPPPPPX"}, {}, "valid", "train_candidate", lambda r: not r["G"]["jerky"]["G1"]),
        "gq90_stops_all": ({(J, "gq90"): "S" * 10}, {}, "valid", "train_candidate",
                           lambda r: not r["G"]["jerky"]["G2"] and not r["G"]["jerky"]["G3"] and r["G"]["jerky"]["acc_rms"]["gq90"] is None and r["G"]["jerky"]["jd8"]["gq90"] is None),
        "one_fault_only": ({}, {(P_, "gq90"): (151.0, 9.0)}, "valid", "train_candidate", lambda r: r["G"]["jerky"]["pass"] and not r["G"]["pause"]["pass"]),
    }
    real = globals()["acc_rms"], globals()["jd8"]
    globals()["acc_rms"], globals()["jd8"] = (lambda q: float(q[0, 0])), (lambda q, _: float(q[0, 1]))
    try:
        for name, (letters, vals, rule, decision, check) in cases.items():
            d = Path(t) / "f2" / name
            _f2_cells(d, {**base, **letters}, vals)
            res = score_f2(d, np.zeros((65, 6)))
            assert (res["stop_rule"], res["decision"]) == (rule, decision), (name, res["stop_rule"], res["decision"], res["R"])
            assert check is None or check(res), name
    finally:
        globals()["acc_rms"], globals()["jd8"] = real
    for name in ("all_pass", "U4", "G0_U"):
        d = Path(t) / "f2" / name
        r = subprocess.run([sys.executable, __file__, "f2", str(d)], capture_output=True, text=True)
        assert r.returncode == 0 and "decision" in json.loads((d / "f2.json").read_text()), (name, r.stderr)


def _dev_cells(root: Path, letters: dict, knocked: int = 0, phase: str = "dev", branches: tuple = DEV_BRANCHES, vals: dict | None = None, gate: bool = True) -> None:
    """letters[(branch, fault)] as _f1b_cells, default all on time ("L" for c speed, "S" for the other speed cells).
    vals[(branch, fault)] = (acc, jd) per cell, either one value or a list indexed by episode (ep0 included): joints then carry them for the patched metrics."""
    for b in branches:
        for f in DEV_FAULTS:
            eps = letters.get((b, f), ("L" if b == "c" else "S") * 10 if f == "speed" else "P" * 10)
            _f1b_cells(root, f, **{b: eps})
            d = root / phase / b / f
            d.parent.mkdir(parents=True, exist_ok=True)
            (root / "f1b" / f"{f}_{b}").rename(d)
            (d / "phase_train").mkdir()
            for e in range(len(eps) + 1):
                q = np.zeros((3, 6))
                if vals is not None:
                    q[:, :2] = [v[e] if isinstance(v, list) else v for v in vals.get((b, f), (100.0, 10.0))]
                np.save(d / "phase_train" / f"ep{e:04d}_joints.npy", q)
                np.save(d / "phase_train" / f"ep{e:04d}_alpha.npy", np.zeros(3, np.float32))
                (d / "phase_train" / f"ep{e:04d}_phases.txt").write_text("TRANSIT TRANSIT TRANSIT")
            k = knocked if (b, f) == ("on_s3", "pause") else 0
            if gate:
                (d / "can_check.jsonl").write_text(json.dumps({"knocked": [{}] * k, "pass": not k}) + "\n")
            mode = {"gq90": "gq"}.get(b, "sac" if b.startswith("on_") else "none")
            pol = f"[Cam45-PW] policy ok {P}/results/train/sac_{b[3:]}.pt\n" if b.startswith("on_") else ""
            (d / "anomaly_run.log").write_text(f"[Cam45-PW] mode={mode} train=0 rand=0 mix=0\n{pol}")
            if not k:
                (d / ".done").touch()


def _dev_selftest(t: str) -> None:
    N, U = "nominal", "speed"
    # name: letter changes, can-gate knock count, halt reasons expected (substrings, in order), check of the result[, file changes]
    dv = lambda b, f, name: lambda d: d / "dev" / b / f / name
    def put(b, f, name, text):
        return lambda d: dv(b, f, name)(d).write_text(text)
    def short(d):  # ep3 of on_s1/weak keeps 2 TRANSIT frames
        np.save(d / "dev/on_s1/weak/phase_train/ep0003_joints.npy", np.zeros((2, 6)))
        np.save(d / "dev/on_s1/weak/phase_train/ep0003_alpha.npy", np.zeros(2, np.float32))
        (d / "dev/on_s1/weak/phase_train/ep0003_phases.txt").write_text("TRANSIT TRANSIT")
    cases = {
        "all_pass": ({}, 0, [], lambda r: r["n_U"] == 10 and all(v["speed"] == "pass" for v in r["policies"].values())),
        "nominal_2": ({("on_s1", N): "SSPPPPPPPP"}, 0, [], lambda r: r["policies"]["on_s1"]["nominal_stops"] == 2),
        "nominal_3": ({("on_s2", N): "SSSPPPPPPP"}, 0, ["on_s2: stops on 3 nominal"], None),
        "U_90": ({("on_s1", U): "SSSSSSSSSX"}, 0, [], lambda r: r["policies"]["on_s1"]["stops_on_U"] == 9),
        "U_below_90": ({("on_s3", U): "SSSSSSSSXX"}, 0, ["on_s3: stops on 8 of |U| = 10"], None),
        "U4": ({("c", U): "LLLLPPPPPP", ("on_s1", U): "PPPPPPPPPP"}, 0, [],
               lambda r: r["n_U"] == 4 and all(v["speed"] == "inconclusive" for v in r["policies"].values())),
        "U5": ({("c", U): "LLLLLPPPPP", ("on_s1", U): "SSSSPPPPPP"}, 0, ["on_s1: stops on 4 of |U| = 5"],
               lambda r: r["n_U"] == 5 and r["policies"]["on_s2"]["speed"] == "pass"),
        "invalid_left_out": ({("on_s1", N): "IPPPPPPPPP"}, 0, [], lambda r: r["cells"]["on_s1/nominal"]["n"] == 9),
        "knocked": ({}, 2, ["on_s3/pause: no .done"], lambda r: r["knocked"]["on_s3"] == 2 and r["policies"]["on_s3"]["nominal_stops"] == 0
                    and r["policies"]["on_s3"]["speed"] == "pass"),
        "can_empty": ({}, 0, ["c/weak: can_check.jsonl missing, empty"], lambda r: r["cells"]["c/weak"]["gate"] is None, put("c", "weak", "can_check.jsonl", "")),
        "can_no_json": ({}, 0, ["off/jerky: can_check.jsonl missing, empty"], None, put("off", "jerky", "can_check.jsonl", "GATE FAIL: ['x']\n")),
        "can_json_second": ({}, 0, [], lambda r: r["cells"]["off/jerky"]["gate"] is True,
                            put("off", "jerky", "can_check.jsonl", 'noise\n{"knocked": [], "pass": true}\n')),
        "no_policy_ok": ({}, 0, ["on_s1/jerky: '[Cam45-PW] policy ok' lines must all load"], None,
                         put("on_s1", "jerky", "anomaly_run.log", "[Cam45-PW] mode=sac train=0 rand=1 mix=0\n")),
        "wrong_policy": ({}, 0, ["on_s2/pause: '[Cam45-PW] policy ok' lines must all load"], None,
                         put("on_s2", "pause", "anomaly_run.log", f"[Cam45-PW] mode=sac train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/sac_s1.pt\n")),
        "nan_and_nominal_3": ({("on_s1", N): "SSSPPPPPPP"}, 0, ["off/pause: Traceback or NaN", "on_s1: stops on 3 nominal"], None,
                              put("off", "pause", "anomaly_run.log", "alpha=nan\n")),
        "two_frames": ({}, 0, [], lambda r: r["cells"]["on_s1/weak"]["short_transit_skipped"] == 1 and r["cells"]["on_s1/jerky"]["short_transit_skipped"] == 0
                       and r["cells"]["on_s1/weak"]["acc_rms"] == 0.0, short),
        "done_gate_fail": ({}, 0, ["gq90/vibration: can gate failed"], lambda r: r["cells"]["gq90/vibration"]["gate"] is False and r["knocked"]["gq90"] == 1,
                           put("gq90", "vibration", "can_check.jsonl", '{"knocked": [{}], "pass": false}\nGATE FAIL: x\n')),
        "empty_dict_first": ({}, 0, [], lambda r: r["cells"]["c/pause"]["gate"] is True,
                             put("c", "pause", "can_check.jsonl", '{}\n{"knocked": [], "pass": true}\n')),
        "old_run_policy": ({}, 0, ["on_s1/nominal: '[Cam45-PW] policy ok' lines must all load"], None,
                           put("on_s1", "nominal", "anomaly_run.log", "[Cam45-PW] mode=sac train=0 rand=0 mix=0\n[Cam45-PW] policy ok /old/run/results/train/sac_s1.pt\n")),
        "baseline_sac": ({}, 0, ["off90/weak: baseline branch loads a policy", "off90/weak: baseline branch has mode=['sac']"], None,
                         put("off90", "weak", "anomaly_run.log", f"[Cam45-PW] mode=sac train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/sac_s1.pt\n")),
    }
    for name, (letters, k, want, check, *mut) in cases.items():
        d = Path(t) / "dev" / name
        _dev_cells(d, letters, k)
        for m in mut:
            m(d)
        res = score_dev(d, np.zeros((65, 6)))
        assert len(res["halt"]) == len(want) and all(w in h for w, h in zip(want, res["halt"])), (name, res["halt"])
        assert check is None or check(res), name
    d = Path(t) / "dev" / "all_pass"
    r = subprocess.run([sys.executable, __file__, "dev", str(d)], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads((d / "dev.json").read_text())["halt"] == [], r.stderr
    log = d / "dev" / "on_s2" / "weak" / "anomaly_run.log"
    log.write_text(f"[Cam45-PW] mode=sac train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\nalpha=nan\n")
    assert score_dev(d, np.zeros((65, 6)))["halt"] == ["on_s2/weak: Traceback or NaN in log"]
    log.write_text(f"[Cam45-PW] mode=gq train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n")
    assert score_dev(d, np.zeros((65, 6)))["halt"] == ["on_s2/weak: mode line '[Cam45-PW] mode=sac train=0' missing"]


def _test_selftest(t: str) -> None:
    near = lambda x, ref, tol=5e-4: x is not None and abs(x - ref) < tol
    ref = newcombe(56, 70, 48, 80)  # Newcombe 1998, table II
    assert near(ref["lo"], 0.0524, 5e-5) and near(ref["hi"], 0.3339, 5e-5) and near(newcombe(40, 40, 40, 40)["lo"], -(1 - 40 / (40 + 1.959963984540054 ** 2)), 1e-12)
    assert wilcoxon_less(np.array([]), np.array([])) is None and wilcoxon_less(np.ones(4), np.ones(4)) is None
    assert near(wilcoxon_less(np.arange(10.0), np.arange(10.0) + 1), 1 / 1024, 1e-12) and near(wilcoxon_less(np.arange(10.0) + 1, np.arange(10.0)), 1.0, 1e-12)
    REC, N, U, W, S6 = ("weak", "jerky", "pause", "vibration"), "nominal", "speed", "weak", "SSSSSSPPPP"
    base = {("off", f): S6 for f in REC}
    ramp = lambda a: [a + 0.1 * e for e in range(11)]
    win = {(b, W): (100.0, ramp(1.0)) for b in ("on_s1", "on_s2", "on_s3")} | {("gq90", W): (100.0, ramp(2.0))}  # on beats gq90 on weak in all 10 pairs
    two_frames = lambda b, f: lambda d: (np.save(d / f"test_b/{b}/{f}/phase_train/ep0003_joints.npy", np.zeros((2, 6))), np.save(d / f"test_b/{b}/{f}/phase_train/ep0003_alpha.npy", np.zeros(2, np.float32)),
                                         (d / f"test_b/{b}/{f}/phase_train/ep0003_phases.txt").write_text("TRANSIT TRANSIT"))
    def alpha(b, e, a):
        return lambda d: np.save(d / f"test_b/{b}/nominal/phase_train/ep{e:04d}_alpha.npy", np.array(a, np.float32))
    def put(b, f, name, text):
        return lambda d: (d / "test_b" / b / f / name).write_text(text)
    pol = lambda r, b, k: r["policies"][b][k]
    # name: letters, vals, can-gate knock count, halt reasons expected, check of the result[, file changes]
    cases = {
        "pass": (base, win, 0, [], lambda r: (
            r["valid"] is True and r["n_U"] == 10 and r["criteria"] == {"1_speed": True, "2_nominal": True, "3_vs_off": True, "4_vs_gq90": True} and r["Q1"] is True and r["Q2"] is True
            and [pol(r, "on_s1", "3_vs_off")["rsr"]["pooled"][k] for k in ("x1", "n1", "x2", "n2")] == [40, 40, 16, 40]
            and near(pol(r, "on_s1", "3_vs_off")["rsr"]["pooled"]["diff"], 0.6, 1e-12) and near(pol(r, "on_s1", "3_vs_off")["rsr"]["pooled"]["lo"], 0.4228)
            and near(pol(r, "on_s1", "3_vs_off")["rsr_on_time"]["pooled"]["lo"], 0.4228)
            and pol(r, "on_s2", "4_vs_gq90")["weak_pairs"] == 10 and near(pol(r, "on_s2", "4_vs_gq90")["wilcoxon_p"], 1 / 1024, 1e-12)
            and near(pol(r, "on_s2", "4_vs_gq90")["jd8_on"], 1.55, 1e-9) and near(pol(r, "on_s2", "4_vs_gq90")["jd8_gq90"], 2.55, 1e-9)
            and near(pol(r, "on_s3", "4_vs_gq90")["rsr_on_time"]["lo"], -0.0876) and near(pol(r, "on_s3", "4_vs_gq90")["rsr_on_time"]["diff"], 0.0, 1e-12)
            and near(r["report"]["off90_minus_off"]["rsr"]["pooled"]["diff"], 0.6, 1e-12) and r["report"]["off90_minus_off"]["rsr_on_time"]["per_fault"]["jerky"]["x2"] == 4
            and near(r["report"]["off90_minus_off"]["rsr_on_time"]["per_fault"]["jerky"]["lo"], 0.2005)
            and near(r["report"]["on_minus_off90"]["on_s1"]["rsr"]["pooled"]["diff"], 0.0, 1e-12)
            and (lambda x: (x["pairs"], x["short_transit_skipped"]) == (10, 0) and near(x["jd8_on"], 1.55, 1e-9) and near(x["jd8_off90"], 10.0, 1e-9))(r["report"]["jd8_on_vs_off90"]["on_s1"]["weak"])
            and r["report"]["stops"]["off"] == {"nominal": 0, "weak": 6, "jerky": 6, "pause": 6, "vibration": 6, "speed": 10} and r["report"]["stops"]["c"]["speed"] == 0
            and r["report"]["nominal_gated"]["on_s2"] == {"episodes": 4, "n": 10} and r["report"]["nominal_gated"]["on_s1"]["episodes"] == 0
            and near(r["cells"]["on_s2/nominal"]["fuzzy_coverage"], 100 * 10 / 30, 1e-9) and r["cells"]["on_s1/nominal"]["fuzzy_coverage"] == 0.0
            and r["cells"]["c/speed"]["timeouts"] == 10 and r["cells"]["on_s1/nominal"]["timeouts"] == 0 and r["cells"]["on_s1/speed"]["timeouts"] == 0
            and r["knocked"] == dict.fromkeys(DEV_BRANCHES, 0) and r["cells"]["off/weak"]["stops"] == 6),
                 *[alpha("on_s2", e, [0.5] * 3) for e in (1, 4, 7)], alpha("on_s2", 2, [0.2, 0.8, 0.1])),  # 0.8 is outside [0.2, 0.8), as paper_may18_phase_a.py
        "q2_fails_2_of_3": (base | {("on_s3", f): "PPPPPPLLLL" for f in REC}, win | {("on_s2", W): (100.0, ramp(3.0)), ("on_s1", N): (151.0, 10.0)}, 0, [], lambda r: (
            r["Q1"] is True and r["Q2"] is False and r["criteria"]["4_vs_gq90"] is False and r["criteria"]["2_nominal"] is True and r["criteria"]["3_vs_off"] is True
            and [pol(r, b, "4_vs_gq90")["pass"] for b in ("on_s1", "on_s2", "on_s3")] == [True, False, False]
            and near(pol(r, "on_s2", "4_vs_gq90")["wilcoxon_p"], 1.0, 1e-12) and near(pol(r, "on_s3", "4_vs_gq90")["wilcoxon_p"], 1 / 1024, 1e-12)
            and pol(r, "on_s3", "4_vs_gq90")["rsr_on_time"]["x1"] == 24 and near(pol(r, "on_s3", "4_vs_gq90")["rsr_on_time"]["diff"], -0.4, 1e-12)
            and near(pol(r, "on_s3", "4_vs_gq90")["rsr_on_time"]["lo"], -0.5540)
            and pol(r, "on_s3", "3_vs_off")["pass"] is False and near(pol(r, "on_s3", "3_vs_off")["rsr_on_time"]["pooled"]["diff"], 0.2, 1e-12)
            and near(pol(r, "on_s3", "3_vs_off")["rsr_on_time"]["pooled"]["lo"], -0.0178) and near(pol(r, "on_s3", "3_vs_off")["rsr"]["pooled"]["lo"], 0.4228)
            and r["cells"]["on_s3/weak"]["timeouts"] == 4
            and pol(r, "on_s1", "2_nominal")["pass"] is False and near(pol(r, "on_s1", "2_nominal")["acc_rms"], 151.0, 1e-9))),
        "U4_inconclusive": (base | {("c", U): "LLLLPPPPPP", ("on_s1", U): "P" * 10}, win, 0, [], lambda r: (
            r["n_U"] == 4 and r["criteria"]["1_speed"] == "inconclusive" and r["Q1"] == "inconclusive" and r["Q2"] == "inconclusive" and r["valid"] is True
            and all(v["1_speed"]["pass"] == "inconclusive" for v in r["policies"].values()))),
        "U4_c3_fails_2_of_3": (base | {("c", U): "LLLLPPPPPP"} | {(b, f): "PPPPPPLLLL" for b in ("on_s2", "on_s3") for f in REC}, win, 0, [], lambda r: (
            r["criteria"]["1_speed"] == "inconclusive" and r["criteria"]["3_vs_off"] is False and r["criteria"]["2_nominal"] is True
            and [pol(r, b, "3_vs_off")["pass"] for b in ("on_s1", "on_s2", "on_s3")] == [True, False, False] and r["Q1"] is False and r["Q2"] is False)),
        "U4_c4_fails": (base | {("c", U): "LLLLPPPPPP"}, {}, 0, [], lambda r: (
            r["criteria"]["1_speed"] == "inconclusive" and r["criteria"]["2_nominal"] is True and r["criteria"]["3_vs_off"] is True
            and r["criteria"]["4_vs_gq90"] is False and r["Q1"] == "inconclusive" and r["Q2"] is False)),
        "invalid_only_in_off": (base | {("off", W): "ISSSSSPPPP"}, win, 0, [], lambda r: (
            r["E"]["weak"] == 9 and pol(r, "on_s1", "4_vs_gq90")["weak_pairs"] == 10 and r["report"]["jd8_on_vs_off90"]["on_s1"]["weak"]["pairs"] == 10
            and pol(r, "on_s1", "3_vs_off")["rsr"]["per_fault"]["weak"]["n2"] == 9 and pol(r, "on_s1", "3_vs_off")["rsr"]["pooled"]["n1"] == 39
            and near(pol(r, "on_s1", "4_vs_gq90")["wilcoxon_p"], 1 / 1024, 1e-12))),
        "all_jd8_diffs_zero": (base, {}, 0, [], lambda r: (
            r["Q1"] is True and r["Q2"] is False and r["criteria"]["4_vs_gq90"] is False and all(v["4_vs_gq90"]["wilcoxon_p"] is None for v in r["policies"].values())
            and pol(r, "on_s1", "4_vs_gq90")["weak_pairs"] == 10 and near(pol(r, "on_s1", "4_vs_gq90")["jd8_on"], 10.0, 1e-9))),
        "no_pairs_and_zero_diffs": (base | {("on_s1", W): "S" * 10}, win | {("on_s2", W): (100.0, 2.0)} | {("gq90", W): (100.0, 2.0)}, 0, [], lambda r: (
            pol(r, "on_s1", "4_vs_gq90")["weak_pairs"] == 0 and pol(r, "on_s1", "4_vs_gq90")["jd8_on"] is None and pol(r, "on_s1", "4_vs_gq90")["wilcoxon_p"] is None
            and pol(r, "on_s2", "4_vs_gq90")["wilcoxon_p"] is None
            # one zero difference dropped, 9 negative pairs. SciPy 1.15.3 (pinned) runs the exact test: p = 1/2^9.
            # SciPy <= 1.10 fell back to the normal approximation when a zero difference was present: p = 0.0038429.
            and near(pol(r, "on_s3", "4_vs_gq90")["wilcoxon_p"], 0.001953125, 1e-9)
            and pol(r, "on_s3", "4_vs_gq90")["pass"] is True and r["criteria"]["4_vs_gq90"] is False and r["Q2"] is False and r["Q1"] is True)),
        "short_transit": (base, win, 0, [], lambda r: (
            pol(r, "on_s1", "2_nominal")["short_transit_skipped"] == 1 and pol(r, "on_s1", "2_nominal")["pairs_acc"] == 9
            and pol(r, "on_s1", "4_vs_gq90")["short_transit_skipped"] == 1 and pol(r, "on_s1", "4_vs_gq90")["weak_pairs"] == 9
            and r["cells"]["on_s1/nominal"]["short_transit_skipped"] == 1 and r["cells"]["on_s1/weak"]["short_transit_skipped"] == 1
            and pol(r, "on_s2", "4_vs_gq90")["weak_pairs"] == 10), lambda d: (two_frames("on_s1", N)(d), two_frames("on_s1", W)(d))),
        "missing_policy_ok": (base, win, 0, ["on_s2/weak: '[Cam45-PW] policy ok' lines must all load"], lambda r: r["valid"] is False and r["Q1"] is True and r["Q2"] is True,
                              put("on_s2", W, "anomaly_run.log", "[Cam45-PW] mode=sac train=0 rand=1 mix=0\n")),
        "knocked": (base, win, 2, ["on_s3/pause: no .done"], lambda r: r["valid"] is False and r["knocked"]["on_s3"] == 2 and r["criteria"] is None and r["Q1"] is None),
        "baseline_sac": (base, win, 0, ["off/pause: baseline branch loads a policy", "off/pause: baseline branch has mode=['sac']"],
                         lambda r: r["valid"] is False and r["criteria"]["3_vs_off"] is True and r["report"] is not None,
                         put("off", "pause", "anomaly_run.log", f"[Cam45-PW] mode=sac train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/sac_s1.pt\n")),
    }
    real = globals()["acc_rms"], globals()["jd8"]
    globals()["acc_rms"], globals()["jd8"] = (lambda q: float(q[0, 0])), (lambda q, _: float(q[0, 1]))
    try:
        for name, (letters, vals, k, want, check, *mut) in cases.items():
            d = Path(t) / "test_b" / name
            _dev_cells(d, letters, k, "test_b", vals=vals)
            for m in mut:
                m(d)
            res = score_test_b(d, np.zeros((65, 6)))
            assert len(res["halt"]) == len(want) and all(w in h for w, h in zip(want, res["halt"])), (name, res["halt"])
            assert res["valid"] is (not want) and {"criteria", "Q1", "Q2", "report"} <= res.keys(), name
            assert check(res), name
        d = Path(t) / "test_b" / "pass"
        r = subprocess.run([sys.executable, __file__, "test_b", str(d)], capture_output=True, text=True)
        assert r.returncode == 0 and json.loads((d / "test_b.json").read_text())["Q2"] is True, r.stderr
        d = Path(t) / "test_b" / "missing_policy_ok"  # halt: exit 1, json still written with the scores
        r = subprocess.run([sys.executable, __file__, "test_b", str(d)], capture_output=True, text=True)
        j = json.loads((d / "test_b.json").read_text())
        assert r.returncode == 1 and j["valid"] is False and j["Q2"] is True and len(j["halt"]) == 1, (r.returncode, r.stderr)
        # block A: 30 cells, description only, no can gate row
        d = Path(t) / "test_a" / "clean"
        _dev_cells(d, {("on_s2", "nominal"): "SSLPPPPPPP", ("off", "weak"): "SSSSSXLPPP"}, phase="test_a", branches=A_BRANCHES, gate=False)
        res = score_test_a(d, np.zeros((65, 6)))
        assert res["halt"] == [] and res["valid"] is True and len(res["cells"]) == 30 and res["gate_rows"] == 0, res["halt"]
        assert res["knocked"] == dict.fromkeys(A_BRANCHES, A_NO_GATE) and all(c["knocked"] == A_NO_GATE and c["gate"] is None for c in res["cells"].values())
        assert [res["cells"]["on_s2/nominal"][k] for k in ("n", "placed", "on_time", "stops", "timeouts")] == [10, 8, 7, 2, 1]
        assert [res["cells"]["off/weak"][k] for k in ("placed", "on_time", "stops", "timeouts")] == [4, 3, 5, 1]  # X: not placed, so not a timeout
        assert near(res["cells"]["off/weak"]["rsr"], 0.4, 1e-12) and near(res["cells"]["off/weak"]["stop_rate"], 0.5, 1e-12) and near(res["cells"]["on_s2/nominal"]["rsr_on_time"], 0.7, 1e-12)
        assert res["cells"]["c/speed"]["rsr_on_time"] == 0.0 and res["cells"]["c/speed"]["timeouts"] == 10 and res["cells"]["c/nominal"]["fuzzy_coverage"] == 0.0
        r = subprocess.run([sys.executable, __file__, "test_a", str(d)], capture_output=True, text=True)
        assert r.returncode == 0 and json.loads((d / "test_a.json").read_text())["halt"] == [], r.stderr
        (d / "test_a" / "on_s1" / "vibration" / "anomaly_run.log").write_text("[Cam45-PW] mode=sac train=0 rand=1 mix=0\nTraceback (most recent call last)\n")
        (d / "test_a" / "off" / "jerky" / "can_check.jsonl").write_text('{"knocked": [{}], "pass": false}\n')  # a gate row, when present, must pass
        (d / "test_a" / "c" / "speed" / ".done").unlink()
        (d / "test_a" / "on_s3" / "pause" / "can_check.jsonl").write_text('{"knocked": [{}, {}], "pass": false}\n')
        (d / "test_a" / "on_s3" / "pause" / ".done").unlink()  # failed gate without .done: halt, and its rows stay out of knocked
        res = score_test_a(d, np.zeros((65, 6)))
        assert len(res["halt"]) == 5 and res["valid"] is False and res["gate_rows"] == 1 and res["halt"][4].startswith("on_s3/pause: no .done"), res["halt"]
        assert res["knocked"] == {"c": A_NO_GATE, "off": 1, "on_s1": A_NO_GATE, "on_s2": A_NO_GATE, "on_s3": A_NO_GATE} and res["cells"]["off/jerky"]["knocked"] == 1
        r = subprocess.run([sys.executable, __file__, "test_a", str(d)], capture_output=True, text=True)
        assert r.returncode == 1 and json.loads((d / "test_a.json").read_text())["valid"] is False, (r.returncode, r.stderr)
        assert res["halt"][0].startswith("c/speed: no .done") and res["halt"][1] == "off/jerky: can gate failed" and res["halt"][2] == "on_s1/vibration: Traceback or NaN in log"
        assert res["halt"][3].startswith("on_s1/vibration: '[Cam45-PW] policy ok' lines must all load")
    finally:
        globals()["acc_rms"], globals()["jd8"] = real


def selftest() -> None:
    q = np.linspace(1.0, 0.0, KREF + 1)[:, None] * np.ones((KREF + 1, 6))
    assert abs(jd8(q, q)) < 1e-12 and abs(jd8(q + 0.01, q) - 0.01 * np.sqrt(6)) < 1e-9
    assert not gate_opened(np.array([0.19, 0.1])) and gate_opened(np.array([0.1, 0.2]))
    assert not gate_opened(np.array([0.2, 0.0])[::-1][:1])  # alpha read at k is the frame of k - 1
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "ok"
        for n, shift in (("ref_noseed", 0), ("new_noseed", 0.002), ("ref_s11", 0), ("new_s11", 0), ("weak1_s11", 0.001)):
            _fake(root / "f0" / n, q + shift, 0.0, n=5)
        assert score_f0(root)["pass"]
        bad = Path(t) / "bad"
        for n, shift in (("ref_noseed", 0), ("new_noseed", 0.004), ("ref_s11", 0), ("new_s11", 0), ("weak1_s11", 0)):
            _fake(bad / "f0" / n, q + shift, 0.0, n=5)
        assert not score_f0(bad)["pass"]
        cases = {"all": (0.05, 0.7, "abort_after_transit:baseline_failsafe", 1, {"1_impact": 1, "2_gate": 1, "3_cases": 1, "4_oracle": 1}),
                 "no_impact": (0.0001, 0.7, "abort_after_transit:baseline_failsafe", 1, {"1_impact": 0, "2_gate": 1, "3_cases": 1, "4_oracle": 1}),
                 "no_gate": (0.05, 0.1, "abort_after_transit:baseline_failsafe", 1, {"1_impact": 1, "2_gate": 0, "3_cases": 1, "4_oracle": 1}),
                 "no_stop": (0.05, 0.7, "", 1, {"1_impact": 1, "2_gate": 1, "3_cases": 0, "4_oracle": 0}),
                 "no_oracle": (0.05, 0.7, "abort_after_transit:baseline_failsafe", 0, {"1_impact": 1, "2_gate": 1, "3_cases": 1, "4_oracle": 0})}
        for name, (lag, a, note, placed, want) in cases.items():
            d = Path(t) / name
            _f1_set(d, q, lag, a, note, placed)
            res = score_f1(d, q)
            assert {k: int(v) for k, v in res["conditions"].items()} == want, (name, res["conditions"])
            assert res["pass"] == all(want.values()), name
        _f1b_selftest(t)
        _f1c_selftest(t)
        _f2_selftest(t)
        _dev_selftest(t)
        _test_selftest(t)
    print("score_f selftest OK (F0 pass/fail, F1 each of the four conditions, F1b, F1c and F2 results, boundaries and decisions, dev halt reasons, block B criteria and block A)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
        sys.exit(0)
    if what not in ("f0", "f1", "f1b", "f1c", "f2", "dev", "test_b", "test_a"):
        sys.exit(__doc__)
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else P / "results"
    out = score_f0(root) if what == "f0" else score_f1b(root) if what == "f1b" else score_f1c(root) if what == "f1c" else score_f2(root, np.load(P / "q_nom.npy")) if what == "f2" else score_dev(root, np.load(P / "q_nom.npy")) if what == "dev" else score_test_b(root, np.load(P / "q_nom.npy")) if what == "test_b" else score_test_a(root, np.load(P / "q_nom.npy")) if what == "test_a" else score_f1(root, np.load(P / "q_nom.npy"))
    (root / f"{what}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    sys.exit((0 if out["valid"] else 1) if what in ("test_b", "test_a") else 0 if what in ("f1b", "f1c", "f2", "dev") or out["pass"] else 1)
