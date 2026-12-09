#!/usr/bin/env python3
"""Appendix A9 report of the preregistration: astar_s2 and jerr_s2 against on_s2 of block B, with gq90 and c
alongside, description only, no pass or fail field. Same rules as score_abl.py (A8), ep0 and INVALID_SUPPLY left out (score_f.rows):
  E per fault      = valid in all 7 block-B branches and in the variant; RSR, RSR on time, stops, speed U (c not on time) are on E.
                     An empty E halts (report null, exit 1).
  rsr_minus[ref]   = variant - ref, ref in on_s2, gq90, c, Newcombe 95 %, description only.
  acc_rms vs_c     = per branch against c, nominal, valid in both, stopped in neither, >= 3 TRANSIT frames in both (as score_test_b).
  jd8[ref]         = variant against ref per fault, same pairing; two-sided paired Wilcoxon, description only.

  score_abl2.py                 scores results/abl2 against results/test_b; writes reports/abl2.json and reports/<today>_abl2.md
  score_abl2.py <results_root>  writes <root>/abl2.json and <root>/abl2.md
  exit 1 when "valid" is false (any halt reason), 0 otherwise
  score_abl2.py selftest        synthetic cells, no Webots
"""
import datetime
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from score_abl import gate_share, wilcoxon2
from score_f import DEV_BRANCHES, DEV_FAULTS, P, _dev_cells, _scan, acc_rms, jd8, newcombe, on_time, policy_ok, score_test_b, stopped, transit
from throughput import tp

ABL, ON = ("astar_s2", "jerr_s2"), "on_s2"
REFS = (ON, "gq90", "c")
REF = DEV_BRANCHES  # c off off90 gq90 on_s1 on_s2 on_s3
REC = ("weak", "jerky", "pause", "vibration")
CALIB = P / "reports/abl2_calib.json"


def log_halt(root: Path, R: dict) -> list:
    """[Cam45-ABL] mode=<astar|jerr> calib_sha=<first 8 of sha256 of reports/abl2_calib.json>, [Cam45-PW] mode=sac train=0, every policy ok line
    loads sac_s2.pt of this folder."""
    halt, calib = [], hashlib.sha256(CALIB.read_bytes()).hexdigest()[:8]
    for b, f in R:
        log = (root / "abl2" / b / f / "anomaly_run.log").read_text()
        want, mode = (P / "results/train/sac_s2.pt").resolve(), b.split("_s")[0]
        ok = [Path(l.split(" policy ok ", 1)[1].strip()).resolve() for l in log.splitlines() if l.startswith("[Cam45-PW] policy ok ")]
        shas = re.findall(rf"^\[Cam45-ABL\] mode={mode} calib_sha=(\w+)", log, re.M)
        if not shas:
            halt.append(f"{b}/{f}: mode line '[Cam45-ABL] mode={mode}' missing")
        elif any(x != calib for x in shas):
            halt.append(f"{b}/{f}: calib_sha {shas} differs from reports/abl2_calib.json ({calib})")
        if "[Cam45-PW] mode=sac train=0" not in log:
            halt.append(f"{b}/{f}: mode line '[Cam45-PW] mode=sac train=0' missing")
        if not ok or any(not policy_ok(x, "results/train/sac_s2.pt") for x in ok):
            halt.append(f"{b}/{f}: '[Cam45-PW] policy ok' lines must all load {want}")
    return halt


def read_errors(root: Path, R) -> tuple:
    """Sums of the [Cam45-ABL] ep=<n> bad_joints=<n> nonfinite_joints=<n> bad_phase=<n> lines per cell; lines = their count, episodes =
    ep*_phases.txt in phase_train; missing_read_error_lines when an episode with a phases file has no line (flag only, duplicates ignored).
    Halt reasons: NaN/inf in any ep*_joints.npy of the cell, or nonfinite_joints > 0."""
    keys, out, halt = ("bad_joints", "nonfinite_joints", "bad_phase"), {}, []
    for b, f in R:
        d = root / "abl2" / b / f
        m = re.findall(r"^\[Cam45-ABL\] ep=(\d+) bad_joints=(\d+) nonfinite_joints=(\d+) bad_phase=(\d+)$", (d / "anomaly_run.log").read_text(), re.M)
        eps = {int(x.name[2:6]) for x in (d / "phase_train").glob("ep*_phases.txt")}
        v = out[f"{b}/{f}"] = {"lines": len(m), "episodes": len(eps), "missing_read_error_lines": bool(eps - {int(x[0]) for x in m}),
                               **{k: sum(int(x[i + 1]) for x in m) for i, k in enumerate(keys)}}
        bad = [x.name for x in sorted((d / "phase_train").glob("ep*_joints.npy")) if not np.isfinite(np.load(x)).all()]
        if bad:
            halt.append(f"{b}/{f}: NaN/inf joints in {bad}")
        if v["nonfinite_joints"]:
            halt.append(f"{b}/{f}: nonfinite_joints = {v['nonfinite_joints']} in the log")
    return out, halt


def score(root: Path, q_nom: np.ndarray) -> dict:
    cells, knocked, R, A, halt = _scan(root, "abl2", ABL, DEV_FAULTS, q_nom)
    halt += log_halt(root, R)
    errors, eh = read_errors(root, R)
    halt += eh
    _, _, T, TA, th = _scan(root, "test_b", REF, DEV_FAULTS, q_nom)
    halt += [f"test_b {h}" for h in th]
    out = {"cells": cells, "knocked": knocked, "halt": halt, "valid": not halt, "read_errors": errors}
    if len(R) < len(ABL) * len(DEV_FAULTS) or len(T) < len(REF) * len(DEV_FAULTS):
        return {**out, "report": None}
    mean = lambda x: float(np.mean(x)) if len(x) else None
    ref_tp = tp(list(T["c", "nominal"].values()), 0)
    rows_of = lambda b, f: R[b, f] if b in ABL else T[b, f]
    dir_of = lambda b, f: root / ("abl2" if b in ABL else "test_b") / b / f
    alpha_of = lambda b, f: A[b, f] if b in ABL else TA[b, f]

    def paired(f: str, b1: str, b2: str, fn) -> tuple:
        """fn(TRANSIT joints) of both branches on episodes valid in both, stopped in neither, >= 3 TRANSIT frames in both (score_test_b.paired)."""
        r1, r2 = rows_of(b1, f), rows_of(b2, f)
        ok = [e for e in sorted(set(r1) & set(r2)) if not stopped(r1[e]) and not stopped(r2[e])]
        qs = {e: (transit(dir_of(b1, f), e, "joints"), transit(dir_of(b2, f), e, "joints")) for e in ok}
        keep = [e for e in ok if min(map(len, qs[e])) >= 3]
        return np.array([fn(qs[e][0]) for e in keep]), np.array([fn(qs[e][1]) for e in keep]), len(ok) - len(keep)

    def acc(b1: str, b2: str) -> dict:
        x, y, short = paired("nominal", b1, b2, acc_rms)
        return {"pairs": len(x), "short_transit_skipped": short, f"acc_rms_{b1}": mean(x), f"acc_rms_{b2}": mean(y), "ratio": mean(x) / mean(y) if len(x) and mean(y) else None}

    def alpha(b: str, f: str) -> dict:
        al = list(alpha_of(b, f).values())
        cat = np.concatenate(al) if al else np.zeros(0)
        g = np.concatenate([gate_share(a) for a in al]) if al else np.zeros(0)
        return {"frames": len(cat), "alpha_mean": mean(cat), "gate_open_share": mean(g),
                "fuzzy_coverage": float(100 * np.mean((cat >= 0.2) & (cat < 0.8))) if len(cat) else None}

    EE = {b: {f: sorted(set(R[b, f]).intersection(*(set(T[x, f]) for x in REF))) for f in DEV_FAULTS} for b in ABL}
    empty = [f"{b}/{f}: no episode valid in all 7 block-B branches and the variant" for b in ABL for f in DEV_FAULTS if not EE[b][f]]
    if empty:
        halt += empty
        return {**out, "valid": False, "E": {b: {f: len(v) for f, v in E.items()} for b, E in EE.items()}, "report": None}
    report = {}
    for b in ABL:
        E, brs = EE[b], (b,) + REFS
        pool = lambda br, fn, fs: (sum(fn(rows_of(br, f)[e]) for f in fs for e in E[f]), sum(len(E[f]) for f in fs))
        rsr = {k: {ref: {"pooled": newcombe(*pool(b, fn, REC), *pool(ref, fn, REC)), "per_fault": {f: newcombe(*pool(b, fn, (f,)), *pool(ref, fn, (f,))) for f in REC}}
                   for ref in REFS}
               for k, fn in (("rsr", lambda r: bool(r["placed"])), ("rsr_on_time", on_time))}
        U = [e for e in E["speed"] if not on_time(T["c", "speed"][e])]
        stops = {f: {"n": len(E[f]), **{br: sum(stopped(rows_of(br, f)[e]) for e in E[f]) for br in brs}} for f in ("nominal",) + REC}
        stops["speed_U"] = {"n_U": len(U), **{br: sum(stopped(rows_of(br, "speed")[e]) for e in U) for br in brs}}
        nominal = {"acc_vs_on": acc(b, ON)}
        for br in brs:
            rs = [rows_of(br, "nominal")[e] for e in E["nominal"]]
            nominal[br] = {"n": len(rs), "on_time": sum(map(on_time, rs)), "rsr_on_time": mean([on_time(r) for r in rs]), "stop_rate": mean([stopped(r) for r in rs]),
                           "acc_vs_c": acc(br, "c") if br != "c" else None}
        jd = {}
        for ref in REFS:
            jd[ref] = {}
            for f in DEV_FAULTS:
                x, y, short = paired(f, b, ref, lambda v: jd8(v, q_nom))
                jd[ref][f] = {"pairs": len(x), "short_transit_skipped": short, f"jd8_{b}": mean(x), f"jd8_{ref}": mean(y), "wilcoxon_two_sided_p": wilcoxon2(x, y)}
        report[b] = {"vs": ON, "refs": list(REFS), "E": {f: len(v) for f, v in E.items()}, "rsr_minus": rsr, "stops": stops, "nominal": nominal, "jd8": jd,
                     "alpha": {br: {f: alpha(br, f) for f in DEV_FAULTS} for br in brs},
                     "tp_0_rel": {br: {f: (lambda v: v / ref_tp if v is not None and ref_tp else None)(tp(list(rows_of(br, f).values()), 0)) for f in DEV_FAULTS} for br in brs}}
    return {**out, "tp_0_ref": ref_tp, "report": report}


def markdown(r: dict) -> str:
    """Tables of the A9 report; numbers as in the json."""
    n = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    nc = lambda x: f"{x['x1']}/{x['n1']} vs {x['x2']}/{x['n2']}, {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    L = ["# Ablation A9: direct alpha* baseline (`astar`) and joint-error baseline (`jerr`)", "",
         "Design: appendix A9 of the preregistration. Numbers: `reports/abl2.json` from `python3 scripts/score_abl2.py`. "
         "Each branch against `on_s2` of block B, with `gq90` and `c` alongside.", "",
         "**Post-test analysis on an opened seed, description only.** A9 changes no definition, criterion, Q1 or Q2 of A6.5. Newcombe intervals and Wilcoxon are descriptive.", "",
         f"`valid` = {r['valid']}; `halt` = {r['halt'] or '[]'}", "",
         "### Read errors per cell (sums of the `[Cam45-ABL] ep=...` lines)", "",
         "| cell | lines | episodes | missing lines | bad_joints | nonfinite_joints | bad_phase |", "|---|---|---|---|---|---|---|"]
    L += [f"| `{c}` | {v['lines']} | {v['episodes']} | {'yes' if v['missing_read_error_lines'] else 'no'} | {v['bad_joints']} | {v['nonfinite_joints']} | "
          f"{v['bad_phase']} |" for c, v in r["read_errors"].items()] + [""]
    if r["report"] is None:
        return "\n".join(L + ["No report (missing cell or empty E)."]) + "\n"
    for b, x in r["report"].items():
        brs = (b,) + tuple(x["refs"])
        L += [f"## `{b}`", "", "E per fault: " + ", ".join(f"{f} {v}" for f, v in x["E"].items()), ""]
        for k, title in (("rsr", "RSR"), ("rsr_on_time", "RSR on time")):
            L += [f"### {title} on the recoverable faults: `{b}` x/n vs ref x/n, difference [Newcombe 95 %]", "",
                  "| ref | pooled | " + " | ".join(REC) + " |", "|---|---|" + "---|" * len(REC)]
            L += [f"| `{ref}` | {nc(v['pooled'])} | " + " | ".join(nc(v["per_fault"][f]) for f in REC) + " |" for ref, v in x["rsr_minus"][k].items()]
            L.append("")
        L += ["### Stops on E (speed: on U)", "", "| fault | n | " + " | ".join(f"`{br}`" for br in brs) + " |", "|---|---|" + "---|" * len(brs)]
        L += [f"| {f} | {v.get('n', v.get('n_U'))} | " + " | ".join(str(v[br]) for br in brs) + " |" for f, v in x["stops"].items()]
        L += ["", "### Nominal", "", "| branch | on time | stop rate | acc_rms | acc_rms of `c` | ratio | pairs |", "|---|---|---|---|---|---|---|"]
        for br in brs:
            v, a = x["nominal"][br], x["nominal"][br]["acc_vs_c"]
            L.append(f"| `{br}` | {v['on_time']}/{v['n']} | {n(v['stop_rate'])} | " +
                     (f"{n(a[f'acc_rms_{br}'], 4)} | {n(a['acc_rms_c'], 4)} | {n(a['ratio'])} | {a['pairs']} |" if a else "- | - | - | - |"))
        a = x["nominal"]["acc_vs_on"]
        L += ["", f"acc_rms `{b}` vs `on_s2` (nominal, pairs {a['pairs']}): {n(a[f'acc_rms_{b}'], 4)} vs {n(a['acc_rms_on_s2'], 4)}, ratio {n(a['ratio'])}", ""]
        L += ["### Paired jd8 (mean; two-sided Wilcoxon, descriptive)", "", "| ref | fault | pairs | `" + b + "` | ref | p |", "|---|---|---|---|---|---|"]
        L += [f"| `{ref}` | {f} | {v['pairs']} | {n(v[f'jd8_{b}'], 4)} | {n(v[f'jd8_{ref}'], 4)} | {n(v['wilcoxon_two_sided_p'], 4)} |"
              for ref, d in x["jd8"].items() for f, v in d.items()]
        L += ["", "### alpha in TRANSIT: mean alpha / gate-open share / Fuzzy Coverage (%)", "",
              "| fault | " + " | ".join(f"`{br}`" for br in brs) + " |", "|---|" + "---|" * len(brs)]
        L += [f"| {f} | " + " | ".join(f"{n(x['alpha'][br][f]['alpha_mean'])} / {n(x['alpha'][br][f]['gate_open_share'])} / {n(x['alpha'][br][f]['fuzzy_coverage'], 1)}" for br in brs) + " |"
              for f in DEV_FAULTS]
        L += ["", f"### Relative TP_0 (against `c`/nominal of block B, TP_0 = {n(r['tp_0_ref'], 1)} cans/h)", "",
              "| fault | " + " | ".join(f"`{br}`" for br in brs) + " |", "|---|" + "---|" * len(brs)]
        L += [f"| {f} | " + " | ".join(n(x["tp_0_rel"][br][f]) for br in brs) + " |" for f in DEV_FAULTS]
        L.append("")
    return "\n".join(L) + "\n"


def selftest() -> None:
    near = lambda x, ref, tol=1e-9: x is not None and abs(x - ref) < tol
    cal = hashlib.sha256(CALIB.read_bytes()).hexdigest()[:8]
    q0 = np.zeros((65, 6))
    with tempfile.TemporaryDirectory() as t:
        def build(d: Path, abl_letters: dict, ref_letters: dict, abl_vals: dict | None = None, ref_vals: dict | None = None):
            _dev_cells(d, ref_letters, phase="test_b", branches=REF, vals=ref_vals)
            _dev_cells(d, abl_letters, phase="abl2", branches=ABL, vals=abl_vals)
            for o in d.glob("*/*/*/outcomes.jsonl"):
                o.write_text("".join(json.dumps({**json.loads(l), "episode_time_s": 2.0}) + "\n" for l in o.read_text().splitlines()))
            for b in ABL:
                for f in DEV_FAULTS:
                    (d / "abl2" / b / f / "anomaly_run.log").write_text(f"[Cam45-ABL] mode={b.split('_s')[0]} calib_sha={cal} D=0.012588\n"
                                                                        f"[Cam45-PW] mode=sac train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n"
                                                                        + "".join(f"[Cam45-ABL] ep={e} bad_joints=0 nonfinite_joints=0 bad_phase=0\n" for e in range(11)))
        ep = lambda a: [a + e for e in range(11)]  # jd8 of constant joints (0, v) is v
        d = Path(t) / "ok"
        # jerr_s2/weak: ep2 INVALID_SUPPLY, ep3 stopped; on_s2/weak: ep5 INVALID_SUPPLY; gq90/weak ep4 stopped; off/weak ep7 INVALID_SUPPLY (E only).
        # jd8 = episode + 10 (jerr_s2), + 11 (on_s2), + 12 (gq90), + 9 (c). Nominal: jerr_s2 stops at ep3, on_s2 at ep6. speed: c late on ep1-6 (U).
        build(d, {("jerr_s2", "weak"): "PISPPPPPPP", ("astar_s2", "speed"): "SSSSSSSSPP", ("jerr_s2", "nominal"): "PPSPPPPPPP"},
              {("on_s2", "weak"): "PPPPIPPPPP", ("gq90", "weak"): "PPPSPPPPPP", ("off", "weak"): "SSSSSSISSS", ("c", "speed"): "LLLLLLPPPP",
               ("on_s2", "nominal"): "PPPPPSPPPP"},
              {("jerr_s2", "weak"): (0.0, ep(10.0))}, {("on_s2", "weak"): (0.0, ep(11.0)), ("gq90", "weak"): (0.0, ep(12.0)), ("c", "weak"): (0.0, ep(9.0))})
        lg = d / "abl2/jerr_s2/weak/anomaly_run.log"
        lg.write_text(lg.read_text().replace("ep=1 bad_joints=0 nonfinite_joints=0 bad_phase=0", "ep=1 bad_joints=2 nonfinite_joints=0 bad_phase=0")
                      .replace("ep=10 bad_joints=0 nonfinite_joints=0 bad_phase=0", "ep=10 bad_joints=1 nonfinite_joints=0 bad_phase=3")
                      + "[Cam45-ABL] ep=10 bad_joints=0 nonfinite_joints=0 bad_phase=0\n")
        lg = d / "abl2/astar_s2/weak/anomaly_run.log"
        lg.write_text(lg.read_text().replace("[Cam45-ABL] ep=10 bad_joints=0 nonfinite_joints=0 bad_phase=0\n", ""))
        np.save(d / "abl2/astar_s2/nominal/phase_train/ep0004_alpha.npy", np.array([0.5, 0.5, 0.1], np.float32))
        for ph, b, m in (("abl2", "jerr_s2", 1.0), ("test_b", "on_s2", 2.0), ("test_b", "gq90", 3.0), ("test_b", "c", 4.0)):  # acc_rms of 3 frames = m * episode
            for e in range(11):
                q = np.zeros((3, 6))
                q[2, 0] = m * e * 0.008 ** 2
                np.save(d / ph / b / "nominal/phase_train" / f"ep{e:04d}_joints.npy", q)
        r = score(d, q0)
        x = r["report"]["jerr_s2"]
        assert r["valid"] and r["halt"] == [] and r["cells"]["jerr_s2/weak"]["n"] == 9 and x["E"]["weak"] == 7 and x["E"]["nominal"] == 10, (r["halt"], x["E"])
        f4 = lambda v: [v[k] for k in ("x1", "n1", "x2", "n2")]
        rs = x["rsr_minus"]["rsr"]
        assert f4(rs["on_s2"]["per_fault"]["weak"]) == [6, 7, 7, 7] and f4(rs["gq90"]["per_fault"]["weak"]) == [6, 7, 6, 7] and f4(rs["c"]["per_fault"]["weak"]) == [6, 7, 7, 7]
        assert f4(rs["on_s2"]["pooled"]) == [36, 37, 37, 37] and f4(rs["gq90"]["pooled"]) == [36, 37, 36, 37]
        assert x["stops"]["weak"] == {"n": 7, "jerr_s2": 1, "on_s2": 0, "gq90": 1, "c": 0}
        y = r["report"]["astar_s2"]
        assert y["stops"]["speed_U"] == {"n_U": 6, "astar_s2": 6, "on_s2": 6, "gq90": 6, "c": 0} and r["cells"]["astar_s2/speed"]["stops"] == 8
        nm, m = x["nominal"], lambda v: float(np.mean(v))
        nb, no = [e for e in range(1, 11) if e != 3], [e for e in range(1, 11) if e != 6]
        assert nm["jerr_s2"]["acc_vs_c"]["pairs"] == 9 and near(nm["jerr_s2"]["acc_vs_c"]["acc_rms_jerr_s2"], m(nb), 1e-6) and near(nm["jerr_s2"]["acc_vs_c"]["ratio"], 0.25, 1e-9)
        assert near(nm["gq90"]["acc_vs_c"]["ratio"], 0.75, 1e-9) and nm["c"]["acc_vs_c"] is None and nm["c"]["on_time"] == 10
        assert nm["acc_vs_on"]["pairs"] == 8 and near(nm["acc_vs_on"]["ratio"], 0.5, 1e-9)
        assert nm["jerr_s2"]["rsr_on_time"] == 0.9 and nm["on_s2"]["stop_rate"] == 0.1
        eps, eg = [1, 4, 6, 7, 8, 9, 10], [1, 5, 6, 7, 8, 9, 10]  # valid and not stopped in both
        j = x["jd8"]
        assert j["on_s2"]["weak"]["pairs"] == 7 and near(j["on_s2"]["weak"]["jd8_jerr_s2"], np.mean(eps) + 10) and near(j["on_s2"]["weak"]["jd8_on_s2"], np.mean(eps) + 11)
        assert j["gq90"]["weak"]["pairs"] == 7 and near(j["gq90"]["weak"]["jd8_gq90"], np.mean(eg) + 12) and near(j["gq90"]["weak"]["wilcoxon_two_sided_p"], 1 / 64)
        assert j["c"]["weak"]["pairs"] == 8 and near(j["c"]["weak"]["jd8_c"], np.mean([1, 4, 5, 6, 7, 8, 9, 10]) + 9)
        al = y["alpha"]["astar_s2"]["nominal"]
        assert near(al["gate_open_share"], 2 / 30) and al["frames"] == 30 and near(al["fuzzy_coverage"], 100 * 2 / 30) and near(al["alpha_mean"], 1.1 / 30, 1e-6)
        assert set(y["alpha"]) == {"astar_s2", "on_s2", "gq90", "c"}
        assert near(x["tp_0_rel"]["on_s2"]["nominal"], 0.9) and near(x["tp_0_rel"]["jerr_s2"]["weak"], 8 / 9) and near(r["tp_0_ref"], 1800.0)
        # on_s2 on E equals block B scored by score_test_b when the variant is valid everywhere (astar_s2)
        tb, z = score_test_b(d, q0), y
        pol = tb["policies"][ON]
        assert z["E"] == tb["E"] and z["stops"]["speed_U"]["n_U"] == tb["n_U"] and z["stops"]["speed_U"][ON] == pol["1_speed"]["stops_on_U"]
        for k in ("rsr", "rsr_on_time"):
            assert [z["rsr_minus"][k][ON]["pooled"][i] for i in ("x2", "n2")] == [pol["3_vs_off"][k]["pooled"][i] for i in ("x1", "n1")]
        v = z["nominal"][ON]["acc_vs_c"]
        assert (v["pairs"], v[f"acc_rms_{ON}"], v["acc_rms_c"]) == (pol["2_nominal"]["pairs_acc"], pol["2_nominal"]["acc_rms"], pol["2_nominal"]["acc_rms_c"])
        assert "fail" not in json.dumps(r) and "pass" not in json.dumps(r["report"])
        md = markdown(r)
        re_ = r["read_errors"]
        assert re_["jerr_s2/weak"] == {"lines": 12, "episodes": 11, "missing_read_error_lines": False, "bad_joints": 3, "nonfinite_joints": 0, "bad_phase": 3}, re_
        assert re_["astar_s2/weak"]["missing_read_error_lines"] is True and re_["astar_s2/weak"]["lines"] == 10 and len(re_) == 12
        assert sum(v["missing_read_error_lines"] for v in re_.values()) == 1 and r["valid"]
        assert "| `jerr_s2/weak` | 12 | 11 | no | 3 | 0 | 3 |" in md and "| `astar_s2/weak` | 10 | 11 | yes | 0 | 0 | 0 |" in md, md
        assert "## `jerr_s2`" in md and "| `gq90` | 36/37 vs 36/37" in md and "| weak | 7 | 1 | 0 | 1 | 0 |" in md, md
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        js = json.loads((d / "abl2.json").read_text())  # CLI uses q_nom.npy, so jd8 differs from r
        assert cli.returncode == 0 and js["valid"] is True and (d / "abl2.md").read_text() == markdown(js), cli.stderr
        # wrong calib_sha, wrong mode, wrong policy, missing cell
        (d / "abl2/jerr_s2/pause/anomaly_run.log").write_text(f"[Cam45-ABL] mode=jerr calib_sha=0123abcd\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n")
        (d / "abl2/astar_s2/jerky/anomaly_run.log").write_text(f"[Cam45-ABL] mode=jerr calib_sha={cal}\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n")
        (d / "abl2/astar_s2/weak/anomaly_run.log").write_text(f"[Cam45-ABL] mode=astar calib_sha={cal}\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s1.pt\n")
        r = score(d, q0)
        assert r["valid"] is False and len(r["halt"]) == 3, r["halt"]
        assert "astar_s2/weak: '[Cam45-PW] policy ok'" in r["halt"][0] and "astar_s2/jerky: mode line '[Cam45-ABL] mode=astar'" in r["halt"][1]
        assert r["halt"][2] == f"jerr_s2/pause: calib_sha ['0123abcd'] differs from reports/abl2_calib.json ({cal})"
        (d / "abl2/astar_s2/vibration/.done").unlink()
        r = score(d, q0)
        assert r["report"] is None and r["halt"][0].startswith("astar_s2/vibration: no .done") and "No report" in markdown(r)
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        assert cli.returncode == 1 and json.loads((d / "abl2.json").read_text())["valid"] is False
        # empty E
        d3 = Path(t) / "empty_E"
        build(d3, {("jerr_s2", "weak"): "I" * 10}, {})
        r = score(d3, q0)
        assert r["valid"] is False and r["report"] is None and r["halt"] == ["jerr_s2/weak: no episode valid in all 7 block-B branches and the variant"], r["halt"]
        d4 = Path(t) / "nonfinite"
        build(d4, {}, {})
        q = np.zeros((3, 6))
        q[1, 2] = np.inf
        np.save(d4 / "abl2/jerr_s2/pause/phase_train/ep0003_joints.npy", q)
        lg = d4 / "abl2/astar_s2/speed/anomaly_run.log"
        lg.write_text(lg.read_text().replace("ep=4 bad_joints=0 nonfinite_joints=0", "ep=4 bad_joints=2 nonfinite_joints=2"))
        r = score(d4, q0)
        assert r["valid"] is False and r["halt"][-2:] == ["astar_s2/speed: nonfinite_joints = 2 in the log", "jerr_s2/pause: NaN/inf joints in ['ep0003_joints.npy']"], r["halt"]
        # missing block B cell
        d2 = Path(t) / "no_ref"
        build(d2, {}, {})
        (d2 / "test_b/on_s2/vibration/.done").unlink()
        r = score(d2, q0)
        assert r["report"] is None and r["halt"] == ["test_b on_s2/vibration: no .done (cell check or can gate failed, or not run)"]
    print("score_abl2 selftest OK (E over the 7 block-B branches and the variant, Newcombe vs on_s2, gq90 and c, on_s2 equal to score_test_b on E, stops incl. "
          "speed U, acc_rms vs c and vs on_s2, jd8 pairs per ref, alpha, throughput, markdown, calib_sha, mode and policy lines, missing cells, empty E, "
          "read errors per cell, missing-lines flag ignoring duplicates, halt on NaN/inf joints files or nonfinite_joints)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
        sys.exit(0)
    if what.startswith("-"):
        sys.exit(__doc__)
    root = Path(what) if what else P / "results"
    out = score(root, np.load(P / "q_nom.npy"))
    js, md = (root / "abl2.json", root / "abl2.md") if what else (P / "reports/abl2.json", P / f"reports/{datetime.date.today():%Y-%m-%d}_abl2.md")
    js.write_text(json.dumps(out, indent=1))
    md.write_text(markdown(out))
    print(json.dumps({k: out[k] for k in ("halt", "valid")}, indent=1), f"\nwrote {js} and {md}")
    sys.exit(0 if out["valid"] else 1)
