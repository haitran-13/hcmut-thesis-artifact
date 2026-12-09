#!/usr/bin/env python3
"""Appendix A8 report of the preregistration: noM2_s<k> and noM3_s<k> against on_s<k> of block B, description only,
no pass or fail field. ep0 and INVALID_SUPPLY are left out (score_f.rows). Episode sets:
  E per fault      = valid in all 7 block-B branches (as score_test_b) and in the variant; RSR, RSR on time, stops, speed U (c not on time) are on E.
                     An empty E halts (report null, exit 1).
  acc_rms vs_c     = per branch (variant, on_s<k>) against c, nominal, valid in both, stopped in neither, >= 3 TRANSIT frames in both: the set
                     of 2_nominal in score_test_b, so on_s<k> equals test_b.json.
  acc_rms vs_on    = variant against on_s<k>, nominal, same rule; description only.
  jd8 pairs (A6.5) = variant against on_s<k> per fault, same rule.


  score_abl.py [results_root]   writes <root>/abl.json; exit 1 when "valid" is false (any halt reason), 0 otherwise
  score_abl.py selftest         synthetic cells, no Webots
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from score_f import DEV_BRANCHES, DEV_FAULTS, P, _dev_cells, _scan, acc_rms, jd8, newcombe, on_time, policy_ok, score_test_b, stopped, transit
from throughput import tp

ABL = tuple(f"{m}_s{k}" for m in ("noM2", "noM3") for k in (1, 2, 3))
REF = DEV_BRANCHES  # c off off90 gq90 on_s1 on_s2 on_s3
REC = ("weak", "jerky", "pause", "vibration")


def log_halt(root: Path, R: dict) -> list:
    """[Cam45-ABL] mode=<mode> calib_sha=<first 8 of sha256 of reports/abl_calib.json> and [Cam45-PW] mode=sac train=0 lines, every policy ok
    line loads sac_s<k>.pt of this folder."""
    halt, calib = [], hashlib.sha256((P / "reports/abl_calib.json").read_bytes()).hexdigest()[:8]
    for b, f in R:
        log = (root / "abl" / b / f / "anomaly_run.log").read_text()
        want = (P / f"results/train/sac_s{b[-1]}.pt").resolve()
        ok = [Path(l.split(" policy ok ", 1)[1].strip()).resolve() for l in log.splitlines() if l.startswith("[Cam45-PW] policy ok ")]
        shas = re.findall(rf"^\[Cam45-ABL\] mode={b[:4]} calib_sha=(\w+)", log, re.M)
        if not shas:
            halt.append(f"{b}/{f}: mode line '[Cam45-ABL] mode={b[:4]}' missing")
        elif any(x != calib for x in shas):
            halt.append(f"{b}/{f}: calib_sha {shas} differs from reports/abl_calib.json ({calib})")
        if "[Cam45-PW] mode=sac train=0" not in log:
            halt.append(f"{b}/{f}: mode line '[Cam45-PW] mode=sac train=0' missing")
        if not ok or any(not policy_ok(x, f"results/train/sac_s{b[-1]}.pt") for x in ok):
            halt.append(f"{b}/{f}: '[Cam45-PW] policy ok' lines must all load {want}")
    return halt


def gate_share(alpha: np.ndarray, enter: float = 0.20, exit_: float = 0.12) -> np.ndarray:
    """Open (1) or closed (0) per TRANSIT step, latched on the alpha the controller reads (one step behind), as score_f.gate_opened."""
    on, out = False, []
    if not len(alpha):
        return np.zeros(0)
    for a in np.concatenate([[0.0], alpha[:-1]]):
        on = (a >= enter) if not on else (a > exit_)
        out.append(on)
    return np.array(out, dtype=float)


def wilcoxon2(x: np.ndarray, y: np.ndarray):
    """Two-sided paired Wilcoxon, description only. None when there is no pair or every difference is 0."""
    from scipy.stats import wilcoxon
    return float(wilcoxon(x, y).pvalue) if len(x) and np.any(x != y) else None


def score(root: Path, q_nom: np.ndarray) -> dict:
    cells, knocked, R, A, halt = _scan(root, "abl", ABL, DEV_FAULTS, q_nom)
    halt += log_halt(root, R)
    _, _, T, TA, th = _scan(root, "test_b", REF, DEV_FAULTS, q_nom)
    halt += [f"test_b {h}" for h in th]
    out = {"cells": cells, "knocked": knocked, "halt": halt, "valid": not halt}
    if len(R) < len(ABL) * len(DEV_FAULTS) or len(T) < len(REF) * len(DEV_FAULTS):
        return {**out, "report": None}
    mean = lambda x: float(np.mean(x)) if len(x) else None
    ref_tp = tp(list(T["c", "nominal"].values()), 0)
    rows_of = lambda b, f: R[b, f] if b in ABL else T[b, f]
    dir_of = lambda b, f: root / ("abl" if b in ABL else "test_b") / b / f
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
        on, E = f"on_s{b[-1]}", EE[b]
        pool = lambda br, fn, fs: (sum(fn(rows_of(br, f)[e]) for f in fs for e in E[f]), sum(len(E[f]) for f in fs))
        rsr = {k: {"pooled": newcombe(*pool(b, fn, REC), *pool(on, fn, REC)), "per_fault": {f: newcombe(*pool(b, fn, (f,)), *pool(on, fn, (f,))) for f in REC}}
               for k, fn in (("rsr", lambda r: bool(r["placed"])), ("rsr_on_time", on_time))}
        U = [e for e in E["speed"] if not on_time(T["c", "speed"][e])]
        stops = {f: {"n": len(E[f]), b: sum(stopped(R[b, f][e]) for e in E[f]), on: sum(stopped(T[on, f][e]) for e in E[f])} for f in ("nominal",) + REC}
        stops["speed_U"] = {"n_U": len(U), b: sum(stopped(R[b, "speed"][e]) for e in U), on: sum(stopped(T[on, "speed"][e]) for e in U)}
        nominal = {"acc_vs_on": acc(b, on)}
        for br in (b, on):
            rs = [rows_of(br, "nominal")[e] for e in E["nominal"]]
            nominal[br] = {"n": len(rs), "on_time": sum(map(on_time, rs)), "rsr_on_time": mean([on_time(r) for r in rs]), "stop_rate": mean([stopped(r) for r in rs]),
                           "acc_vs_c": acc(br, "c")}
        jd = {}
        for f in DEV_FAULTS:
            x, y, short = paired(f, b, on, lambda v: jd8(v, q_nom))
            jd[f] = {"pairs": len(x), "short_transit_skipped": short, f"jd8_{b}": mean(x), f"jd8_{on}": mean(y), "wilcoxon_two_sided_p": wilcoxon2(x, y)}
        report[b] = {"vs": on, "E": {f: len(v) for f, v in E.items()}, "rsr_minus_on": rsr, "stops": stops, "nominal": nominal, "jd8": jd,
                     "alpha": {br: {f: alpha(br, f) for f in DEV_FAULTS} for br in (b, on)},
                     "tp_0_rel": {br: {f: (lambda v: v / ref_tp if v is not None and ref_tp else None)(tp(list(rows_of(br, f).values()), 0)) for f in DEV_FAULTS} for br in (b, on)}}
    return {**out, "tp_0_ref": ref_tp, "report": report}


def selftest() -> None:
    near = lambda x, ref, tol=1e-9: x is not None and abs(x - ref) < tol
    assert gate_share(np.array([0.3, 0.15, 0.1, 0.5])).tolist() == [0, 1, 1, 0] and gate_share(np.zeros(0)).tolist() == [] and wilcoxon2(np.ones(3), np.ones(3)) is None
    cal = hashlib.sha256((P / "reports/abl_calib.json").read_bytes()).hexdigest()[:8]
    with tempfile.TemporaryDirectory() as t:
        def build(d: Path, abl_letters: dict, ref_letters: dict, abl_vals: dict | None = None, ref_vals: dict | None = None):
            _dev_cells(d, ref_letters, phase="test_b", branches=REF, vals=ref_vals)
            _dev_cells(d, abl_letters, phase="abl", branches=ABL, vals=abl_vals)
            for o in d.glob("*/*/*/outcomes.jsonl"):
                o.write_text("".join(json.dumps({**json.loads(l), "episode_time_s": 2.0}) + "\n" for l in o.read_text().splitlines()))
            for b in ABL:
                for f in DEV_FAULTS:
                    (d / "abl" / b / f / "anomaly_run.log").write_text(f"[Cam45-ABL] mode={b[:4]} calib_sha={cal}\n[Cam45-PW] mode=sac train=0 rand=1 mix=0\n"
                                                                       f"[Cam45-PW] policy ok {P}/results/train/sac_s{b[-1]}.pt\n")
        ep = lambda a: [a + e for e in range(11)]  # one value per episode, ep0 included: jd8 of constant joints (0, v) is v
        d = Path(t) / "ok"
        # noM2_s1/weak: ep2 INVALID_SUPPLY, ep3 stopped; on_s1/weak: ep5 INVALID_SUPPLY; off/weak: ep7 INVALID_SUPPLY (E only, not the jd8 pairs);
        # jd8 = episode + 10 (noM2_s1) and episode + 11 (on_s1). Nominal: noM2_s1 stops at ep3, on_s1 at ep6.
        build(d, {("noM2_s1", "weak"): "PISPPPPPPP", ("noM3_s2", "speed"): "SSSSSSSSPP", ("noM2_s1", "nominal"): "PPSPPPPPPP"},
              {("on_s1", "weak"): "PPPPIPPPPP", ("off", "weak"): "SSSSSSISSS", ("c", "speed"): "LLLLLLPPPP", ("on_s1", "nominal"): "PPPPPSPPPP"},
              {("noM2_s1", "weak"): (0.0, ep(10.0))}, {("on_s1", "weak"): (0.0, ep(11.0))})
        np.save(d / "abl/noM3_s1/nominal/phase_train/ep0004_alpha.npy", np.array([0.5, 0.5, 0.1], np.float32))
        for ph, b, m in (("abl", "noM2_s1", 1.0), ("test_b", "on_s1", 2.0), ("test_b", "c", 4.0)):  # acc_rms of 3 frames = m * episode
            for e in range(11):
                q = np.zeros((3, 6))
                q[2, 0] = m * e * 0.008 ** 2
                np.save(d / ph / b / "nominal/phase_train" / f"ep{e:04d}_joints.npy", q)
        r = score(d, np.zeros((65, 6)))
        x = r["report"]["noM2_s1"]
        assert r["valid"] and r["halt"] == [] and r["cells"]["noM2_s1/weak"]["n"] == 9 and x["E"]["weak"] == 7 and x["E"]["nominal"] == 10, (r["halt"], x["E"])
        assert [x["rsr_minus_on"]["rsr"]["per_fault"]["weak"][k] for k in ("x1", "n1", "x2", "n2")] == [6, 7, 7, 7]
        assert [x["rsr_minus_on"]["rsr"]["pooled"][k] for k in ("x1", "n1", "x2", "n2")] == [36, 37, 37, 37] and x["stops"]["weak"] == {"n": 7, "noM2_s1": 1, "on_s1": 0}
        n, m = x["nominal"], lambda v: float(np.mean(v))  # nominal: noM2_s1 stops at ep3, on_s1 at ep6; acc_rms = 1, 2, 4 x episode
        nb, no = [e for e in range(1, 11) if e != 3], [e for e in range(1, 11) if e != 6]
        assert n["noM2_s1"]["acc_vs_c"]["pairs"] == 9 and near(n["noM2_s1"]["acc_vs_c"]["acc_rms_noM2_s1"], m(nb), 1e-6) and near(n["noM2_s1"]["acc_vs_c"]["acc_rms_c"], 4 * m(nb), 1e-6)
        assert n["on_s1"]["acc_vs_c"]["pairs"] == 9 and near(n["on_s1"]["acc_vs_c"]["acc_rms_on_s1"], 2 * m(no), 1e-6) and near(n["on_s1"]["acc_vs_c"]["ratio"], 0.5, 1e-9)
        assert n["acc_vs_on"]["pairs"] == 8 and near(n["acc_vs_on"]["acc_rms_noM2_s1"], m([1, 2, 4, 5, 7, 8, 9, 10]), 1e-6) and near(n["acc_vs_on"]["ratio"], 0.5, 1e-9)
        assert n["noM2_s1"]["rsr_on_time"] == 0.9 and n["on_s1"]["stop_rate"] == 0.1 and n["noM2_s1"]["n"] == 10
        eps = [1, 4, 6, 7, 8, 9, 10]  # valid in noM2_s1 and on_s1, not stopped (ep7 counts: invalid only in off)
        assert x["jd8"]["weak"]["pairs"] == 7 and near(x["jd8"]["weak"]["jd8_noM2_s1"], np.mean(eps) + 10) and near(x["jd8"]["weak"]["jd8_on_s1"], np.mean(eps) + 11)
        assert near(x["jd8"]["weak"]["wilcoxon_two_sided_p"], 1 / 64)
        y = r["report"]["noM3_s2"]
        assert y["stops"]["speed_U"] == {"n_U": 6, "noM3_s2": 6, "on_s2": 6} and y["vs"] == "on_s2"
        assert r["cells"]["noM3_s2/speed"]["stops"] == 8
        assert near(r["report"]["noM3_s1"]["alpha"]["noM3_s1"]["nominal"]["gate_open_share"], 2 / 30) and r["report"]["noM3_s1"]["alpha"]["noM3_s1"]["nominal"]["frames"] == 30
        assert near(r["report"]["noM3_s1"]["alpha"]["noM3_s1"]["nominal"]["fuzzy_coverage"], 100 * 2 / 30) and near(r["report"]["noM3_s1"]["alpha"]["noM3_s1"]["nominal"]["alpha_mean"], 1.1 / 30, 1e-6)
        assert near(x["tp_0_rel"]["on_s1"]["nominal"], 0.9) and near(x["tp_0_rel"]["noM2_s1"]["weak"], 8 / 9) and near(r["tp_0_ref"], 1800.0)
        # on_s<k> on E equals block B scored by score_test_b when the variant is valid everywhere (noM3_s3, noM3_s1)
        tb = score_test_b(d, np.zeros((65, 6)))
        for b in ("noM3_s3", "noM3_s1", "noM2_s3"):
            on, z = f"on_s{b[-1]}", r["report"][b]
            pol = tb["policies"][on]
            assert z["E"] == tb["E"] and z["stops"]["speed_U"]["n_U"] == tb["n_U"] == pol["1_speed"]["n_U"] and z["stops"]["speed_U"][on] == pol["1_speed"]["stops_on_U"]
            for k in ("rsr", "rsr_on_time"):
                assert [z["rsr_minus_on"][k]["pooled"][i] for i in ("x2", "n2")] == [pol["3_vs_off"][k]["pooled"][i] for i in ("x1", "n1")]
                assert all([z["rsr_minus_on"][k]["per_fault"][f][i] for i in ("x2", "n2")] == [pol["3_vs_off"][k]["per_fault"][f][i] for i in ("x1", "n1")] for f in REC)
            assert (z["nominal"][on]["on_time"], z["nominal"][on]["n"]) == (pol["2_nominal"]["on_time"], pol["2_nominal"]["n"])
        for b in ("noM2_s1", "noM3_s1", "noM3_s3"):  # acc_rms of on_s<k> against c equals 2_nominal of score_test_b, also when the variant stops where on_s<k> does not
            on = f"on_s{b[-1]}"
            v, pol = r["report"][b]["nominal"][on]["acc_vs_c"], tb["policies"][on]["2_nominal"]
            assert (v["pairs"], v["short_transit_skipped"], v[f"acc_rms_{on}"], v["acc_rms_c"]) == (pol["pairs_acc"], pol["short_transit_skipped"], pol["acc_rms"], pol["acc_rms_c"])
            assert v["ratio"] == (pol["acc_rms"] / pol["acc_rms_c"] if pol["acc_rms_c"] else None)
        assert "fail" not in json.dumps(r) and "pass" not in json.dumps(r["report"])
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        assert cli.returncode == 0 and json.loads((d / "abl.json").read_text())["valid"] is True, cli.stderr
        # wrong calib_sha
        (d / "abl/noM3_s2/weak/anomaly_run.log").write_text(f"[Cam45-ABL] mode=noM3 calib_sha=0123abcd\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n")
        r = score(d, np.zeros((65, 6)))
        assert r["valid"] is False and r["halt"] == [f"noM3_s2/weak: calib_sha ['0123abcd'] differs from reports/abl_calib.json ({cal})"], r["halt"]
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        assert cli.returncode == 1
        (d / "abl/noM3_s2/weak/anomaly_run.log").write_text(f"[Cam45-ABL] mode=noM3 calib_sha={cal}\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n")
        # missing cell, wrong mode line, wrong policy
        (d / "abl/noM3_s3/pause/.done").unlink()
        (d / "abl/noM2_s2/jerky/anomaly_run.log").write_text(f"[Cam45-ABL] mode=noM3 calib_sha={cal}\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s2.pt\n")
        (d / "abl/noM2_s3/weak/anomaly_run.log").write_text(f"[Cam45-ABL] mode=noM2 calib_sha={cal}\n[Cam45-PW] mode=sac train=0\n[Cam45-PW] policy ok {P}/results/train/sac_s1.pt\n")
        r = score(d, np.zeros((65, 6)))
        assert r["valid"] is False and r["report"] is None and len(r["halt"]) == 3, r["halt"]
        assert r["halt"][0].startswith("noM3_s3/pause: no .done") and "noM2_s2/jerky: mode line '[Cam45-ABL] mode=noM2'" in r["halt"][1] and "noM2_s3/weak: '[Cam45-PW] policy ok'" in r["halt"][2]
        cli = subprocess.run([sys.executable, __file__, str(d)], capture_output=True, text=True)
        assert cli.returncode == 1 and json.loads((d / "abl.json").read_text())["valid"] is False
        # empty E: every weak episode of noM3_s1 is INVALID_SUPPLY
        d3 = Path(t) / "empty_E"
        build(d3, {("noM3_s1", "weak"): "I" * 10}, {})
        r = score(d3, np.zeros((65, 6)))
        assert r["valid"] is False and r["report"] is None and r["halt"] == ["noM3_s1/weak: no episode valid in all 7 block-B branches and the variant"], r["halt"]
        assert r["E"]["noM3_s1"]["weak"] == 0 and r["E"]["noM2_s1"]["weak"] == 10
        cli = subprocess.run([sys.executable, __file__, str(d3)], capture_output=True, text=True)
        assert cli.returncode == 1 and json.loads((d3 / "abl.json").read_text())["report"] is None, cli.stderr
        # missing block B cell
        d2 = Path(t) / "no_ref"
        build(d2, {}, {})
        (d2 / "test_b/on_s2/vibration/.done").unlink()
        r = score(d2, np.zeros((65, 6)))
        assert r["report"] is None and r["halt"] == ["test_b on_s2/vibration: no .done (cell check or can gate failed, or not run)"]
    print("score_abl selftest OK (E over the 7 block-B branches and the variant, on_s<k> equal to score_test_b on E, acc_rms vs c equal to score_test_b and vs on_s<k>, empty E, "
          "jd8 pairs, ep0 and INVALID_SUPPLY out, speed U, gate share incl. empty, throughput, calib_sha, missing cells, log lines)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
        sys.exit(0)
    if what.startswith("-"):
        sys.exit(__doc__)
    root = Path(what) if what else P / "results"
    out = score(root, np.load(P / "q_nom.npy"))
    (root / "abl.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("halt", "valid")}, indent=1))
    sys.exit(0 if out["valid"] else 1)
