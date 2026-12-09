#!/usr/bin/env python3
"""Appendix A9.1 report of the preregistration: astar_s1 against on_s1 and astar_s3 against on_s3 of block B, with gq90
and c alongside, description only, no pass or fail field. Same rules as score_abl2.py (A9), generalised over the policy seed of the branch:
  E per fault      = valid in all 7 block-B branches and in the variant; RSR, RSR on time, stops, speed U (c not on time) are on E.
                     An empty E halts (report null, exit 1).
  rsr_minus[ref]   = variant - ref, ref in on_s<k>, gq90, c, Newcombe 95 %, description only.
  acc_rms vs_c     = per branch against c, nominal, valid in both, stopped in neither, >= 3 TRANSIT frames in both (as score_test_b).
  jd8[ref]         = variant against ref per fault, same pairing; two-sided paired Wilcoxon, description only.
  policy           = every [Cam45-PW] policy ok line of astar_s<k> loads results/train/sac_s<k>.pt.
  run_config       = seed 71, n 40, world dev_abl2, branch and scenario as the cell folder.
  a91_reading      = |astar_sK - on_sK| of RSR (pooled, per fault) and stops on speed U, within_1 when all <= 1; description only.

  score_abl3.py                 scores results/abl3 against results/test_b; writes reports/abl3.json and reports/<today>_abl3.md
  score_abl3.py <results_root>  writes <root>/abl3.json and <root>/abl3.md
  exit 1 when "valid" is false (any halt reason) or when either output file already exists (nothing written), 0 otherwise
  score_abl3.py selftest        synthetic cells, no Webots
"""
import datetime
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from score_abl import gate_share, wilcoxon2
from score_abl2 import CALIB, REC
from score_f import DEV_BRANCHES, DEV_FAULTS, P, _dev_cells, _scan, acc_rms, jd8, newcombe, on_time, policy_ok, score_test_b, stopped, transit
from throughput import tp

ABL = ("astar_s1", "astar_s3")
REF = DEV_BRANCHES  # c off off90 gq90 on_s1 on_s2 on_s3
seed = lambda b: b.rsplit("_s", 1)[1]


def log_halt(root: Path, phase: str, R: dict) -> list:
    """score_abl2.log_halt for any phase folder; every policy ok line of <mode>_s<k> loads sac_s<k>.pt of this folder."""
    halt, calib = [], hashlib.sha256(CALIB.read_bytes()).hexdigest()[:8]
    for b, f in R:
        log = (root / phase / b / f / "anomaly_run.log").read_text()
        want, mode = (P / f"results/train/sac_s{seed(b)}.pt").resolve(), b.rsplit("_s", 1)[0]
        ok = [Path(l.split(" policy ok ", 1)[1].strip()).resolve() for l in log.splitlines() if l.startswith("[Cam45-PW] policy ok ")]
        shas = re.findall(rf"^\[Cam45-ABL\] mode={mode} calib_sha=(\w+)", log, re.M)
        if not shas:
            halt.append(f"{b}/{f}: mode line '[Cam45-ABL] mode={mode}' missing")
        elif any(x != calib for x in shas):
            halt.append(f"{b}/{f}: calib_sha {shas} differs from reports/abl2_calib.json ({calib})")
        if "[Cam45-PW] mode=sac train=0" not in log:
            halt.append(f"{b}/{f}: mode line '[Cam45-PW] mode=sac train=0' missing")
        if not ok or any(not policy_ok(x, f"results/train/sac_s{seed(b)}.pt") for x in ok):
            halt.append(f"{b}/{f}: '[Cam45-PW] policy ok' lines must all load {want}")
    return halt


def read_errors(root: Path, phase: str, R) -> tuple:
    """score_abl2.read_errors for any phase folder."""
    keys, out, halt = ("bad_joints", "nonfinite_joints", "bad_phase"), {}, []
    for b, f in R:
        d = root / phase / b / f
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


def config_halt(root: Path, phase: str, R) -> list:
    """run_config.txt of each cell: seed 71, n 40, world dev_abl2, branch and scenario as its folder, extra PW_RAND=1 on the recoverable faults only."""
    halt = []
    for b, f in R:
        p = root / phase / b / f / "run_config.txt"
        if not p.exists():
            halt.append(f"{b}/{f}: run_config.txt missing")
            continue
        c = dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l)
        want = {"branch": b, "seed": "71", "n": "40", "scenario": f, "world": "dev_abl2", "extra": "PW_RAND=1" if f in REC else ""}
        bad = {k: c.get(k) for k, v in want.items() if c.get(k) != v}
        if bad:
            halt.append(f"{b}/{f}: run_config.txt {bad} differs from {want}")
    return halt


def a91_reading(report: dict) -> dict:
    """Reading rule of A9.1, description only: within_1 when |astar_sK - on_sK| of pooled RSR and of stops on speed U are each <= 1 episode;
    per-fault RSR differences are listed but not part of the rule."""
    out = {}
    for b, x in report.items():
        on = x["vs"]
        d = lambda v1, v2: {b: v1, on: v2, "abs_diff": abs(v1 - v2)}
        rs = x["rsr_minus"]["rsr"][on]
        v = {"rsr_pooled": d(rs["pooled"]["x1"], rs["pooled"]["x2"]),
             "rsr_per_fault": {f: d(rs["per_fault"][f]["x1"], rs["per_fault"][f]["x2"]) for f in REC},
             "stops_speed_U": d(x["stops"]["speed_U"][b], x["stops"]["speed_U"][on])}
        v["within_1"] = max(v["rsr_pooled"]["abs_diff"], v["stops_speed_U"]["abs_diff"]) <= 1
        out[b] = v
    return {**out, "both_within_1": all(v["within_1"] for v in out.values())}


def write(out: dict, js: Path, md: Path) -> bool:
    """Both texts are built before any file is opened; False when a target exists. On any error the files this call created are removed and it re-raises."""
    if js.exists() or md.exists():
        return False
    texts, made = ((js, json.dumps(out, indent=1)), (md, markdown(out))), []
    try:
        for p, t in texts:
            with p.open("x", encoding="utf-8") as fh:
                made.append(p)
                fh.write(t)
    except BaseException:
        for p in made:
            p.unlink(missing_ok=True)
        raise
    return True


def score(root: Path, q_nom: np.ndarray, phase: str = "abl3", abl: tuple = ABL) -> dict:
    """score_abl2.score with the phase folder and branches as arguments; each branch <mode>_s<k> is set against on_s<k>."""
    cells, knocked, R, A, halt = _scan(root, phase, abl, DEV_FAULTS, q_nom)
    halt += log_halt(root, phase, R) + config_halt(root, phase, R)
    errors, eh = read_errors(root, phase, R)
    halt += eh
    _, _, T, TA, th = _scan(root, "test_b", REF, DEV_FAULTS, q_nom)
    halt += [f"test_b {h}" for h in th]
    out = {"cells": cells, "knocked": knocked, "halt": halt, "valid": not halt, "read_errors": errors, "a91_reading": None}
    if len(R) < len(abl) * len(DEV_FAULTS) or len(T) < len(REF) * len(DEV_FAULTS):
        return {**out, "report": None}
    mean = lambda x: float(np.mean(x)) if len(x) else None
    ref_tp = tp(list(T["c", "nominal"].values()), 0)
    rows_of = lambda b, f: R[b, f] if b in abl else T[b, f]
    dir_of = lambda b, f: root / (phase if b in abl else "test_b") / b / f
    alpha_of = lambda b, f: A[b, f] if b in abl else TA[b, f]

    def paired(f: str, b1: str, b2: str, fn) -> tuple:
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

    EE = {b: {f: sorted(set(R[b, f]).intersection(*(set(T[x, f]) for x in REF))) for f in DEV_FAULTS} for b in abl}
    empty = [f"{b}/{f}: no episode valid in all 7 block-B branches and the variant" for b in abl for f in DEV_FAULTS if not EE[b][f]]
    if empty:
        halt += empty
        return {**out, "valid": False, "E": {b: {f: len(v) for f, v in E.items()} for b, E in EE.items()}, "report": None}
    report = {}
    for b in abl:
        on = f"on_s{seed(b)}"
        E, refs = EE[b], (on, "gq90", "c")
        brs = (b,) + refs
        pool = lambda br, fn, fs: (sum(fn(rows_of(br, f)[e]) for f in fs for e in E[f]), sum(len(E[f]) for f in fs))
        rsr = {k: {ref: {"pooled": newcombe(*pool(b, fn, REC), *pool(ref, fn, REC)), "per_fault": {f: newcombe(*pool(b, fn, (f,)), *pool(ref, fn, (f,))) for f in REC}}
                   for ref in refs}
               for k, fn in (("rsr", lambda r: bool(r["placed"])), ("rsr_on_time", on_time))}
        U = [e for e in E["speed"] if not on_time(T["c", "speed"][e])]
        stops = {f: {"n": len(E[f]), **{br: sum(stopped(rows_of(br, f)[e]) for e in E[f]) for br in brs}} for f in ("nominal",) + REC}
        stops["speed_U"] = {"n_U": len(U), **{br: sum(stopped(rows_of(br, "speed")[e]) for e in U) for br in brs}}
        nominal = {"acc_vs_on": acc(b, on)}
        for br in brs:
            rs = [rows_of(br, "nominal")[e] for e in E["nominal"]]
            nominal[br] = {"n": len(rs), "on_time": sum(map(on_time, rs)), "rsr_on_time": mean([on_time(r) for r in rs]), "stop_rate": mean([stopped(r) for r in rs]),
                           "acc_vs_c": acc(br, "c") if br != "c" else None}
        jd = {}
        for ref in refs:
            jd[ref] = {}
            for f in DEV_FAULTS:
                x, y, short = paired(f, b, ref, lambda v: jd8(v, q_nom))
                jd[ref][f] = {"pairs": len(x), "short_transit_skipped": short, f"jd8_{b}": mean(x), f"jd8_{ref}": mean(y), "wilcoxon_two_sided_p": wilcoxon2(x, y)}
        report[b] = {"vs": on, "refs": list(refs), "E": {f: len(v) for f, v in E.items()}, "rsr_minus": rsr, "stops": stops, "nominal": nominal, "jd8": jd,
                     "alpha": {br: {f: alpha(br, f) for f in DEV_FAULTS} for br in brs},
                     "tp_0_rel": {br: {f: (lambda v: v / ref_tp if v is not None and ref_tp else None)(tp(list(rows_of(br, f).values()), 0)) for f in DEV_FAULTS} for br in brs}}
    return {**out, "tp_0_ref": ref_tp, "report": report, "a91_reading": a91_reading(report) if out["valid"] else None}


def markdown(r: dict) -> str:
    """score_abl2.markdown with the reference of each branch read from the json."""
    n = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    nc = lambda x: f"{x['x1']}/{x['n1']} vs {x['x2']}/{x['n2']}, {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    L = ["# Ablation A9.1: direct alpha* baseline (`astar`) with policy seeds 1 and 3", "",
         "Design: appendix A9.1 of the preregistration. Numbers: `reports/abl3.json` from `python3 scripts/score_abl3.py`. "
         "`astar_s1` against `on_s1` and `astar_s3` against `on_s3` of block B, with `gq90` and `c` alongside.", "",
         "**Post-test analysis on an opened seed, description only.** A9.1 changes no definition, criterion, Q1 or Q2 of A6.5. Newcombe intervals and Wilcoxon are descriptive.", "",
         f"`valid` = {r['valid']}; `halt` = {r['halt'] or '[]'}", "",
         "### Read errors per cell (sums of the `[Cam45-ABL] ep=...` lines)", "",
         "| cell | lines | episodes | missing lines | bad_joints | nonfinite_joints | bad_phase |", "|---|---|---|---|---|---|---|"]
    L += [f"| `{c}` | {v['lines']} | {v['episodes']} | {'yes' if v['missing_read_error_lines'] else 'no'} | {v['bad_joints']} | {v['nonfinite_joints']} | "
          f"{v['bad_phase']} |" for c, v in r["read_errors"].items()] + [""]
    a = r.get("a91_reading")
    if a is None:
        L += ["A9.1 reading: not computed (invalid run)", ""]
    if r["report"] is None:
        return "\n".join(L + ["No report (missing cell or empty E)."]) + "\n"
    dd = lambda v, b, on: f"{v[b]} vs {v[on]} ({v['abs_diff']})"
    if a is not None:
        L += ["### A9.1 reading rule (description only): `astar_sK` vs `on_sK`, |difference| in episodes; within 1 uses RSR pooled and stops speed U only", "",
              "| branch | RSR pooled | " + " | ".join(f"RSR {f}" for f in REC) + " | stops speed U | within 1 |", "|---|---|" + "---|" * len(REC) + "---|---|"]
        L += [f"| `{b}` | {dd(v['rsr_pooled'], b, x['vs'])} | " + " | ".join(dd(v["rsr_per_fault"][f], b, x["vs"]) for f in REC) +
              f" | {dd(v['stops_speed_U'], b, x['vs'])} | {v['within_1']} |" for b, x in r["report"].items() for v in (a[b],)]
        L += ["", f"both_within_1 = {a['both_within_1']}", ""]
    for b, x in r["report"].items():
        on, brs = x["vs"], (b,) + tuple(x["refs"])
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
        L += ["", f"acc_rms `{b}` vs `{on}` (nominal, pairs {a['pairs']}): {n(a[f'acc_rms_{b}'], 4)} vs {n(a[f'acc_rms_{on}'], 4)}, ratio {n(a['ratio'])}", ""]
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
    log_of = lambda b, pol: f"[Cam45-ABL] mode=astar calib_sha={cal} D=0.012588\n[Cam45-PW] mode=sac train=0 rand=1 mix=0\n[Cam45-PW] policy ok {P}/results/train/{pol}\n"
    with tempfile.TemporaryDirectory() as t:
        def build(d: Path, abl_letters: dict, ref_letters: dict, abl_vals: dict | None = None, ref_vals: dict | None = None):
            _dev_cells(d, ref_letters, phase="test_b", branches=REF, vals=ref_vals)
            _dev_cells(d, abl_letters, phase="abl3", branches=ABL, vals=abl_vals)
            for o in d.glob("*/*/*/outcomes.jsonl"):
                o.write_text("".join(json.dumps({**json.loads(l), "episode_time_s": 2.0}) + "\n" for l in o.read_text().splitlines()))
            for b in ABL:
                for f in DEV_FAULTS:
                    (d / "abl3" / b / f / "run_config.txt").write_text(f"branch={b}\nseed=71\nn=40\nscenario={f}\nworld=dev_abl2\nextra={'PW_RAND=1' if f in REC else ''}\n")
                    (d / "abl3" / b / f / "anomaly_run.log").write_text(log_of(b, f"sac_s{seed(b)}.pt")
                                                                        + "".join(f"[Cam45-ABL] ep={e} bad_joints=0 nonfinite_joints=0 bad_phase=0\n" for e in range(11)))
        ep = lambda a: [a + e for e in range(11)]  # jd8 of constant joints (0, v) is v
        d = Path(t) / "ok"
        # astar_s1/weak: ep2 INVALID_SUPPLY, ep3 stopped; on_s1/weak: ep5 INVALID_SUPPLY; gq90/weak ep4 stopped; off/weak ep7 INVALID_SUPPLY (E only).
        # jd8 = episode + 10 (astar_s1), + 11 (on_s1), + 12 (gq90), + 9 (c). Nominal: astar_s1 stops at ep3, on_s1 at ep6. speed: c late on ep1-6 (U).
        # on_s3/jerky stops at ep8: astar_s3 must be set against on_s3, not on_s1.
        build(d, {("astar_s1", "weak"): "PISPPPPPPP", ("astar_s3", "speed"): "SSSSSSSSPP", ("astar_s1", "nominal"): "PPSPPPPPPP"},
              {("on_s1", "weak"): "PPPPIPPPPP", ("gq90", "weak"): "PPPSPPPPPP", ("off", "weak"): "SSSSSSISSS", ("c", "speed"): "LLLLLLPPPP",
               ("on_s1", "nominal"): "PPPPPSPPPP", ("on_s3", "jerky"): "PPPPPPPSPP"},
              {("astar_s1", "weak"): (0.0, ep(10.0))}, {("on_s1", "weak"): (0.0, ep(11.0)), ("gq90", "weak"): (0.0, ep(12.0)), ("c", "weak"): (0.0, ep(9.0))})
        lg = d / "abl3/astar_s1/weak/anomaly_run.log"
        lg.write_text(lg.read_text().replace("ep=1 bad_joints=0 nonfinite_joints=0 bad_phase=0", "ep=1 bad_joints=2 nonfinite_joints=0 bad_phase=0")
                      .replace("ep=10 bad_joints=0 nonfinite_joints=0 bad_phase=0", "ep=10 bad_joints=1 nonfinite_joints=0 bad_phase=3")
                      + "[Cam45-ABL] ep=10 bad_joints=0 nonfinite_joints=0 bad_phase=0\n")
        lg = d / "abl3/astar_s3/weak/anomaly_run.log"
        lg.write_text(lg.read_text().replace("[Cam45-ABL] ep=10 bad_joints=0 nonfinite_joints=0 bad_phase=0\n", ""))
        np.save(d / "abl3/astar_s3/nominal/phase_train/ep0004_alpha.npy", np.array([0.5, 0.5, 0.1], np.float32))
        for ph, b, m in (("abl3", "astar_s1", 1.0), ("test_b", "on_s1", 2.0), ("test_b", "gq90", 3.0), ("test_b", "c", 4.0)):  # acc_rms of 3 frames = m * episode
            for e in range(11):
                q = np.zeros((3, 6))
                q[2, 0] = m * e * 0.008 ** 2
                np.save(d / ph / b / "nominal/phase_train" / f"ep{e:04d}_joints.npy", q)
        r = score(d, q0)
        x = r["report"]["astar_s1"]
        assert r["valid"] and r["halt"] == [] and r["cells"]["astar_s1/weak"]["n"] == 9 and x["E"]["weak"] == 7 and x["E"]["nominal"] == 10, (r["halt"], x["E"])
        assert x["vs"] == "on_s1" and x["refs"] == ["on_s1", "gq90", "c"] and r["report"]["astar_s3"]["refs"] == ["on_s3", "gq90", "c"]
        f4 = lambda v: [v[k] for k in ("x1", "n1", "x2", "n2")]
        rs = x["rsr_minus"]["rsr"]
        assert f4(rs["on_s1"]["per_fault"]["weak"]) == [6, 7, 7, 7] and f4(rs["gq90"]["per_fault"]["weak"]) == [6, 7, 6, 7] and f4(rs["c"]["per_fault"]["weak"]) == [6, 7, 7, 7]
        assert f4(rs["on_s1"]["pooled"]) == [36, 37, 37, 37] and f4(rs["gq90"]["pooled"]) == [36, 37, 36, 37]
        assert x["stops"]["weak"] == {"n": 7, "astar_s1": 1, "on_s1": 0, "gq90": 1, "c": 0}
        y = r["report"]["astar_s3"]
        assert y["stops"]["speed_U"] == {"n_U": 6, "astar_s3": 6, "on_s3": 6, "gq90": 6, "c": 0} and r["cells"]["astar_s3/speed"]["stops"] == 8
        assert y["stops"]["jerky"] == {"n": 10, "astar_s3": 0, "on_s3": 1, "gq90": 0, "c": 0} and x["stops"]["jerky"]["on_s1"] == 0
        assert f4(y["rsr_minus"]["rsr"]["on_s3"]["per_fault"]["jerky"]) == [10, 10, 9, 10]
        nm, m = x["nominal"], lambda v: float(np.mean(v))
        nb = [e for e in range(1, 11) if e != 3]
        assert nm["astar_s1"]["acc_vs_c"]["pairs"] == 9 and near(nm["astar_s1"]["acc_vs_c"]["acc_rms_astar_s1"], m(nb), 1e-6) and near(nm["astar_s1"]["acc_vs_c"]["ratio"], 0.25, 1e-9)
        assert near(nm["gq90"]["acc_vs_c"]["ratio"], 0.75, 1e-9) and nm["c"]["acc_vs_c"] is None and nm["c"]["on_time"] == 10
        assert nm["acc_vs_on"]["pairs"] == 8 and near(nm["acc_vs_on"]["ratio"], 0.5, 1e-9)
        assert nm["astar_s1"]["rsr_on_time"] == 0.9 and nm["on_s1"]["stop_rate"] == 0.1
        eps, eg = [1, 4, 6, 7, 8, 9, 10], [1, 5, 6, 7, 8, 9, 10]  # valid and not stopped in both
        j = x["jd8"]
        assert j["on_s1"]["weak"]["pairs"] == 7 and near(j["on_s1"]["weak"]["jd8_astar_s1"], np.mean(eps) + 10) and near(j["on_s1"]["weak"]["jd8_on_s1"], np.mean(eps) + 11)
        assert j["gq90"]["weak"]["pairs"] == 7 and near(j["gq90"]["weak"]["jd8_gq90"], np.mean(eg) + 12) and near(j["gq90"]["weak"]["wilcoxon_two_sided_p"], 1 / 64)
        assert j["c"]["weak"]["pairs"] == 8 and near(j["c"]["weak"]["jd8_c"], np.mean([1, 4, 5, 6, 7, 8, 9, 10]) + 9)
        assert y["jd8"]["on_s3"]["jerky"]["pairs"] == 9 and set(y["jd8"]) == {"on_s3", "gq90", "c"}
        al = y["alpha"]["astar_s3"]["nominal"]
        assert near(al["gate_open_share"], 2 / 30) and al["frames"] == 30 and near(al["fuzzy_coverage"], 100 * 2 / 30) and near(al["alpha_mean"], 1.1 / 30, 1e-6)
        assert set(y["alpha"]) == {"astar_s3", "on_s3", "gq90", "c"}
        assert near(x["tp_0_rel"]["on_s1"]["nominal"], 0.9) and near(x["tp_0_rel"]["astar_s1"]["weak"], 8 / 9) and near(r["tp_0_ref"], 1800.0)
        # on_s3 on E equals block B scored by score_test_b when the variant is valid everywhere (astar_s3)
        tb, z = score_test_b(d, q0), y
        pol = tb["policies"]["on_s3"]
        assert z["E"] == tb["E"] and z["stops"]["speed_U"]["n_U"] == tb["n_U"] and z["stops"]["speed_U"]["on_s3"] == pol["1_speed"]["stops_on_U"]
        for k in ("rsr", "rsr_on_time"):
            assert [z["rsr_minus"][k]["on_s3"]["pooled"][i] for i in ("x2", "n2")] == [pol["3_vs_off"][k]["pooled"][i] for i in ("x1", "n1")]
        v = z["nominal"]["on_s3"]["acc_vs_c"]
        assert (v["pairs"], v["acc_rms_on_s3"], v["acc_rms_c"]) == (pol["2_nominal"]["pairs_acc"], pol["2_nominal"]["acc_rms"], pol["2_nominal"]["acc_rms_c"])
        assert "fail" not in json.dumps(r) and "pass" not in json.dumps(r["report"])
        md = markdown(r)
        re_ = r["read_errors"]
        assert re_["astar_s1/weak"] == {"lines": 12, "episodes": 11, "missing_read_error_lines": False, "bad_joints": 3, "nonfinite_joints": 0, "bad_phase": 3}, re_
        assert re_["astar_s3/weak"]["missing_read_error_lines"] is True and re_["astar_s3/weak"]["lines"] == 10 and len(re_) == 12
        assert sum(v["missing_read_error_lines"] for v in re_.values()) == 1 and r["valid"]
        assert "| `astar_s1/weak` | 12 | 11 | no | 3 | 0 | 3 |" in md and "| `astar_s3/weak` | 10 | 11 | yes | 0 | 0 | 0 |" in md, md
        assert "## `astar_s1`" in md and "| `gq90` | 36/37 vs 36/37" in md and "| weak | 7 | 1 | 0 | 1 | 0 |" in md and "acc_rms `astar_s3` vs `on_s3`" in md, md
        a = r["a91_reading"]
        assert a["astar_s1"]["rsr_pooled"] == {"astar_s1": 36, "on_s1": 37, "abs_diff": 1} and a["astar_s1"]["rsr_per_fault"]["weak"]["abs_diff"] == 1
        assert a["astar_s3"]["rsr_per_fault"]["jerky"] == {"astar_s3": 10, "on_s3": 9, "abs_diff": 1} and a["astar_s3"]["stops_speed_U"]["abs_diff"] == 0
        assert a["astar_s1"]["within_1"] and a["astar_s3"]["within_1"] and a["both_within_1"] is True and "both_within_1 = True" in md, a
        # write: a markdown error leaves no file; a second target that cannot be created removes the first, never an older file
        try:
            write({}, d / "w.json", d / "w.md")
            raise AssertionError("markdown({}) must raise")
        except KeyError:
            assert not (d / "w.json").exists() and not (d / "w.md").exists()
        try:
            write(r, d / "w.json", d / "no_dir" / "w.md")
            raise AssertionError("missing folder must raise")
        except FileNotFoundError:
            assert not (d / "w.json").exists()
        (d / "w.md").write_text("old")
        assert write(r, d / "w.json", d / "w.md") is False and not (d / "w.json").exists() and (d / "w.md").read_text() == "old"
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        js = json.loads((d / "abl3.json").read_text())  # CLI uses q_nom.npy, so jd8 differs from r
        assert cli.returncode == 0 and js["valid"] is True and (d / "abl3.md").read_text() == markdown(js), cli.stderr
        # existing output: exit 1, nothing written
        before = [(d / x).read_bytes() for x in ("abl3.json", "abl3.md")]
        (d / "abl3.md").unlink()
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        assert cli.returncode == 1 and (d / "abl3.json").read_bytes() == before[0] and not (d / "abl3.md").exists() and "exists" in cli.stdout, cli.stdout
        (d / "abl3.json").unlink()
        # wrong policy seed: astar_s1 loading sac_s3.pt, astar_s3 loading sac_s1.pt next to its own; wrong calib_sha, wrong mode
        (d / "abl3/astar_s1/weak/anomaly_run.log").write_text(log_of("astar_s1", "sac_s3.pt"))
        (d / "abl3/astar_s3/pause/anomaly_run.log").write_text(log_of("astar_s3", "sac_s3.pt") + f"[Cam45-PW] policy ok {P}/results/train/sac_s1.pt\n")
        (d / "abl3/astar_s1/jerky/anomaly_run.log").write_text(log_of("astar_s1", "sac_s1.pt").replace("mode=astar", "mode=jerr"))
        (d / "abl3/astar_s3/vibration/anomaly_run.log").write_text(log_of("astar_s3", "sac_s3.pt").replace(cal, "0123abcd"))
        r = score(d, q0)
        assert r["valid"] is False and len(r["halt"]) == 4, r["halt"]
        assert r["halt"][0] == f"astar_s1/weak: '[Cam45-PW] policy ok' lines must all load {(P / 'results/train/sac_s1.pt').resolve()}", r["halt"]
        assert r["halt"][1] == "astar_s1/jerky: mode line '[Cam45-ABL] mode=astar' missing"
        assert r["halt"][2] == f"astar_s3/pause: '[Cam45-PW] policy ok' lines must all load {(P / 'results/train/sac_s3.pt').resolve()}"
        assert r["halt"][3] == f"astar_s3/vibration: calib_sha ['0123abcd'] differs from reports/abl2_calib.json ({cal})"
        assert r["report"] is not None and r["a91_reading"] is None and "A9.1 reading: not computed (invalid run)" in markdown(r)
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        assert cli.returncode == 1 and json.loads((d / "abl3.json").read_text())["valid"] is False
        (d / "abl3/astar_s3/vibration/.done").unlink()
        r = score(d, q0)
        assert r["report"] is None and r["halt"][0].startswith("astar_s3/vibration: no .done") and "No report" in markdown(r)
        # empty E
        d3 = Path(t) / "empty_E"
        build(d3, {("astar_s3", "weak"): "I" * 10}, {})
        r = score(d3, q0)
        assert r["valid"] is False and r["report"] is None and r["halt"] == ["astar_s3/weak: no episode valid in all 7 block-B branches and the variant"], r["halt"]
        d4 = Path(t) / "nonfinite"
        build(d4, {}, {})
        q = np.zeros((3, 6))
        q[1, 2] = np.inf
        np.save(d4 / "abl3/astar_s3/pause/phase_train/ep0003_joints.npy", q)
        lg = d4 / "abl3/astar_s1/speed/anomaly_run.log"
        lg.write_text(lg.read_text().replace("ep=4 bad_joints=0 nonfinite_joints=0", "ep=4 bad_joints=2 nonfinite_joints=2"))
        r = score(d4, q0)
        assert r["valid"] is False and r["halt"][-2:] == ["astar_s1/speed: nonfinite_joints = 2 in the log", "astar_s3/pause: NaN/inf joints in ['ep0003_joints.npy']"], r["halt"]
        # missing block B cell
        d2 = Path(t) / "no_ref"
        build(d2, {}, {})
        (d2 / "test_b/on_s3/vibration/.done").unlink()
        r = score(d2, q0)
        assert r["report"] is None and r["halt"] == ["test_b on_s3/vibration: no .done (cell check or can gate failed, or not run)"]
        # within_1 false: astar_s3 never stops on speed, on_s3 stops on all 10 U episodes.
        # within_1 true: astar_s1 weak -2 and jerky +2 against on_s1, pooled 0 (per-fault RSR is not in the rule)
        d6 = Path(t) / "a91"
        build(d6, {("astar_s3", "speed"): "P" * 10, ("astar_s1", "weak"): "SSPPPPPPPP"}, {("on_s1", "jerky"): "SSPPPPPPPP"})
        a = score(d6, q0)["a91_reading"]
        assert a["astar_s3"]["stops_speed_U"] == {"astar_s3": 0, "on_s3": 10, "abs_diff": 10} and a["astar_s3"]["within_1"] is False
        v = a["astar_s1"]
        assert v["rsr_pooled"] == {"astar_s1": 38, "on_s1": 38, "abs_diff": 0} and v["rsr_per_fault"]["weak"] == {"astar_s1": 8, "on_s1": 10, "abs_diff": 2}
        assert v["rsr_per_fault"]["jerky"] == {"astar_s1": 10, "on_s1": 8, "abs_diff": 2} and v["within_1"] is True and a["both_within_1"] is False, a
        # run_config.txt: wrong seed, PW_RAND on nominal, no PW_RAND on weak, missing file
        d7 = Path(t) / "config"
        build(d7, {}, {})
        c = d7 / "abl3/astar_s1/nominal/run_config.txt"
        c.write_text(c.read_text().replace("seed=71", "seed=61").replace("extra=\n", "extra=PW_RAND=1\n"))
        c = d7 / "abl3/astar_s3/weak/run_config.txt"
        c.write_text(c.read_text().replace("extra=PW_RAND=1", "extra="))
        (d7 / "abl3/astar_s3/speed/run_config.txt").unlink()
        r = score(d7, q0)
        assert r["valid"] is False and len(r["halt"]) == 3 and r["halt"][0].startswith("astar_s1/nominal: run_config.txt {'seed': '61', 'extra': 'PW_RAND=1'}"), r["halt"]
        assert r["halt"][1].startswith("astar_s3/weak: run_config.txt {'extra': ''}") and r["halt"][2] == "astar_s3/speed: run_config.txt missing", r["halt"]
        # the generalised path on an abl2 folder (phase and branch as arguments) loads sac_s2.pt and sets astar_s2 against on_s2
        d5 = Path(t) / "abl2_path"
        build(d5, {}, {})
        (d5 / "abl2").mkdir()
        shutil.move(d5 / "abl3/astar_s1", d5 / "abl2/astar_s2")
        for lg in (d5 / "abl2/astar_s2").glob("*/anomaly_run.log"):
            lg.write_text(lg.read_text().replace("sac_s1.pt", "sac_s2.pt"))
        for c in (d5 / "abl2/astar_s2").glob("*/run_config.txt"):
            c.write_text(c.read_text().replace("astar_s1", "astar_s2"))
        r = score(d5, q0, phase="abl2", abl=("astar_s2",))
        assert r["valid"] and list(r["report"]) == ["astar_s2"] and r["report"]["astar_s2"]["refs"] == ["on_s2", "gq90", "c"], r["halt"]
    print("score_abl3 selftest OK (astar_s1 vs on_s1 and astar_s3 vs on_s3, E over the 7 block-B branches and the variant, Newcombe vs on_s<k>, gq90 and c, "
          "on_s3 equal to score_test_b on E, stops incl. speed U, acc_rms vs c and vs on_s<k>, jd8 pairs per ref, alpha, throughput, markdown, calib_sha, "
          "mode and per-seed policy lines, missing cells, empty E, read errors, halt on NaN/inf joints, run_config, A9.1 reading rule, safe write, existing output not overwritten, abl2 path)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
        sys.exit(0)
    if what.startswith("-"):
        sys.exit(__doc__)
    root = Path(what) if what else P / "results"
    js, md = (root / "abl3.json", root / "abl3.md") if what else (P / "reports/abl3.json", P / f"reports/{datetime.date.today():%Y-%m-%d}_abl3.md")
    if js.exists() or md.exists():
        print(f"{js if js.exists() else md} exists; nothing written")
        sys.exit(1)
    out = score(root, np.load(P / "q_nom.npy"))
    if not write(out, js, md):
        print(f"{js} or {md} exists or cannot be written; nothing written")
        sys.exit(1)
    print(json.dumps({k: out[k] for k in ("halt", "valid")}, indent=1), f"\nwrote {js} and {md}")
    sys.exit(0 if out["valid"] else 1)
