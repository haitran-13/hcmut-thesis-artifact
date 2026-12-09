#!/usr/bin/env python3
"""Appendix A8, A8.1 and A8.2 of the preregistration: dev calibration of the ablation constants, offline, no Webots.
Reads only results/dev/c (seed 61), ep1-ep20. Writes reports/abl_bank.npy and reports/abl_calib.json.

  a. Replay the full alpha (abl_core, as camera_detect_c4) on every fault of dev c with torch seeds 0-4, torch.manual_seed(k) once before ep1.
     A8.1 check: per fault, on TRANSIT frames, mean alpha, share alpha >= 0.20 and share alpha >= 0.90; the median over the 5 replays must
     be within 0.01 of the stored ep*_alpha.npy. The largest per-frame difference is printed, description only.
  b. Bank: every TRANSIT embedding of dev c/nominal ep1-ep20, saved as reports/abl_bank.npy (seed-free, same bytes on every run).
  c. A8.2: tau = P99 of the replayed KL on TRANSIT frames of c/nominal, pooled over the 5 replays; a, b map the median and P99 of r
     (nearest-bank distance, leave one episode out) onto those of the pooled KL. The same constants per replay are reported; each pooled
     constant must lie in [min, max] of its 5 per-seed values.
  d. Description only: share of TRANSIT frames with alpha >= 0.20 and >= 0.90 per mode and fault, replay with seed 0.
The runner's env (p_t floor 30/45, spike threshold 1.0) is set before abl_core reads it. The replay does not draw the extra random numbers
of the controller's episode-end [Detect] pass; under A8.1 any seed is an equally valid draw of the sampling noise.
Exit 1, nothing written, when the A8.1 check or the [min, max] check fails.

  calib_abl.py
  calib_abl.py --bank-only   rebuild reports/abl_bank.npy only and check its sha256 against reports/abl_calib.json (no replay, json untouched);
                             exit 1, nothing written, when it differs
"""
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
os.environ.update(CAM45_PRED_ERROR_HIGH="30", CAM45_PRED_ERROR_CRITICAL="45", CAM45_ALPHA_X3_SPIKE_HARD="1.0")  # as run_pw.sh
sys.path.insert(0, str(P / "webots/controllers/camera_detect_abl"))
import abl_core  # noqa: E402
import torch  # noqa: E402
from score_f import DEV_FAULTS  # noqa: E402

DEV, EPS, SEEDS, TOL = P / "results/dev/c", range(1, 21), range(5), 0.01
ANFIS, RSSM = P / "models/anfis/dev/anfis_kx_k10_x0.124703.pt", P / "models/rssm/rssm_c4.pt"
QTY = ("mean", "ge_020", "ge_090")


def episode(f: str, e: int):
    s = DEV / f / "phase_train" / f"ep{e:04d}"
    ph = np.array(Path(f"{s}_phases.txt").read_text().split())
    return np.load(f"{s}_emb.npy"), np.load(f"{s}_joints.npy"), ph, np.load(f"{s}_x3.npy"), np.load(f"{s}_alpha.npy")


def replay(core, f: str, bank_without=None) -> dict:
    """{episode: (alpha per frame, e per frame or nan where no TRANSIT step ran)}, ep1-ep20 in order, as the controller."""
    out = {}
    for e in EPS:
        emb, jnt, ph, x3, _ = episode(f, e)
        if bank_without:
            core.bank = bank_without(e)
        core.reset()
        al, es = [], []
        for t in range(len(emb)):
            al.append(core.step(emb[t], list(jnt[t]), str(ph[t]), float(x3[t]), e))
            es.append(core.e if ph[t] == "TRANSIT" and core.k else np.nan)
        out[e] = np.array(al), np.array(es)
    return out


def stats(a: np.ndarray) -> dict:
    return {"mean": float(a.mean()), "ge_020": float(np.mean(a >= 0.20)), "ge_090": float(np.mean(a >= 0.90))}


def transit_alpha(f: str, run: dict | None = None) -> np.ndarray:
    return np.concatenate([(run[e][0] if run else episode(f, e)[4])[episode(f, e)[2] == "TRANSIT"] for e in EPS])


def nominal_bank():
    tr = {e: episode("nominal", e)[2] == "TRANSIT" for e in EPS}
    embs = {e: episode("nominal", e)[0] for e in EPS}
    return tr, embs, np.concatenate([embs[e][tr[e]] for e in EPS]).astype(np.float32)


def bank_only() -> int:
    want = json.loads((P / "reports/abl_calib.json").read_text())["bank_sha256"]
    buf = io.BytesIO()
    np.save(buf, nominal_bank()[2])
    got = hashlib.sha256(buf.getvalue()).hexdigest()
    if got != want:
        print(f"STOP: rebuilt bank sha256 {got} differs from abl_calib.json {want}; nothing written")
        return 1
    (P / "reports/abl_bank.npy").write_bytes(buf.getvalue())
    print(f"wrote reports/abl_bank.npy (sha256 {got}, matches abl_calib.json)")
    return 0


def main() -> int:
    anfis, rssm = abl_core.load_anfis(ANFIS), abl_core.load_rssm(RSSM)
    # b. bank and leave-one-episode-out r on the TRANSIT frames that have a KL (no first frame of an episode)
    tr, embs, bank = nominal_bank()
    owner = np.concatenate([np.full(tr[e].sum(), e) for e in EPS])
    has_e = {e: tr[e] & (np.arange(len(tr[e])) > 0) for e in EPS}
    r = np.concatenate([np.linalg.norm(embs[e][has_e[e]][:, None] - bank[owner != e][None], axis=2).min(axis=1) for e in EPS])
    rq = {"median": float(np.median(r)), "p99": float(np.percentile(r, 99))}
    # a. and c. per seed
    stored = {f: stats(transit_alpha(f)) for f in DEV_FAULTS}
    rep, frame_diff, per_seed, full0, kls = {f: [] for f in DEV_FAULTS}, {f: 0.0 for f in DEV_FAULTS}, [], {}, []

    def scale(kl: np.ndarray) -> dict:
        kq = {"kl_median": float(np.median(kl)), "kl_p99": float(np.percentile(kl, 99))}
        a = (kq["kl_p99"] - kq["kl_median"]) / (rq["p99"] - rq["median"])
        return {**kq, "tau": kq["kl_p99"], "a": a, "b": kq["kl_median"] - a * rq["median"]}

    for k in SEEDS:
        torch.manual_seed(k)
        core = abl_core.Alpha("full", anfis=anfis, rssm=rssm)
        for f in DEV_FAULTS:
            run = replay(core, f)
            if k == 0:
                full0[f] = run
            rep[f].append(stats(transit_alpha(f, run)))
            frame_diff[f] = max(frame_diff[f], max(float(np.abs(run[e][0] - episode(f, e)[4]).max()) for e in EPS))
            if f == "nominal":
                kl = np.concatenate([run[e][1][has_e[e]] for e in EPS])
                assert len(kl) == len(r) and np.isfinite(kl).all(), "KL frames differ from r frames"
                kls.append(kl)
                per_seed.append({"seed": k, **scale(kl)})
        print(f"seed {k} replayed", flush=True)
    check = {f: {q: {"stored": stored[f][q], "replay": [x[q] for x in rep[f]], "replay_median": float(np.median([x[q] for x in rep[f]]))} for q in QTY}
             for f in DEV_FAULTS}
    for f in DEV_FAULTS:
        for q in QTY:
            check[f][q]["diff"] = check[f][q]["replay_median"] - check[f][q]["stored"]
    pooled = scale(np.concatenate(kls))
    const = {}
    for c in ("tau", "a", "b"):
        v = [x[c] for x in per_seed]
        const[c] = {"pooled": pooled[c], "values": v, "min": min(v), "max": max(v), "in_range": min(v) <= pooled[c] <= max(v)}
    print(f"{'fault':10s} {'quantity':8s} {'stored':>8s} {'replay_med':>10s} {'diff':>8s}   max frame diff")
    for f in DEV_FAULTS:
        for q in QTY:
            x = check[f][q]
            print(f"{f:10s} {q:8s} {x['stored']:8.4f} {x['replay_median']:10.4f} {x['diff']:+8.4f}   {frame_diff[f]:.4f}")
    for c, x in const.items():
        print(f"{c}: pooled {x['pooled']:.6f} values {[round(v, 6) for v in x['values']]} in [min, max] {x['in_range']}")
    print(f"pooled KL: median {pooled['kl_median']:.6f} p99 {pooled['kl_p99']:.6f} frames {sum(map(len, kls))}")
    print(f"r: median {rq['median']:.6f} p99 {rq['p99']:.6f} frames {len(r)}; bank {bank.shape}")
    fails = [f"{f}/{q}" for f in DEV_FAULTS for q in QTY if abs(check[f][q]["diff"]) > TOL] + [c for c, x in const.items() if not x["in_range"]]
    if fails:
        print(f"STOP: A8.1 check or [min, max] check failed: {fails}; nothing written")
        return 1
    # d. seed 0 replay of each mode, description only; noM2 on c/nominal leaves the episode out of the bank
    tau, a, b = pooled["tau"], pooled["a"], pooled["b"]
    look = {"full": {f: stats(transit_alpha(f, full0[f])) for f in DEV_FAULTS}}
    torch.manual_seed(0)
    core = abl_core.Alpha("noM3", rssm=rssm, tau=tau)
    look["noM3"] = {f: stats(transit_alpha(f, replay(core, f))) for f in DEV_FAULTS}
    core = abl_core.Alpha("noM2", anfis=anfis, bank=bank, a=a, b=b)
    look["noM2"] = {f: stats(transit_alpha(f, replay(core, f, (lambda e: bank[owner != e]) if f == "nominal" else (lambda e: bank)))) for f in DEV_FAULTS}
    print(f"{'mode':5s} {'fault':10s} {'ge_020':>7s} {'ge_090':>7s}")
    for m, v in look.items():
        for f in DEV_FAULTS:
            print(f"{m:5s} {f:10s} {v[f]['ge_020']:7.4f} {v[f]['ge_090']:7.4f}")
    np.save(P / "reports/abl_bank.npy", bank)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    out = {"tau": tau, "a": a, "b": b, "constants": const, "per_seed": per_seed, "pooled_kl_quantiles": {k: pooled[k] for k in ("kl_median", "kl_p99")}, "r_quantiles": rq,
           "frames": {"bank": len(bank), "r": len(r), "kl_per_seed": len(r), "kl_pooled": sum(map(len, kls))},
           "bank_sha256": sha(P / "reports/abl_bank.npy"), "bank_shape": list(bank.shape), "check_a8_1": check, "tolerance": TOL,
           "max_frame_diff": frame_diff, "look_4d_seed0": look,
           "source": {"dev": "results/dev/c, seed 61, ep1-ep20, TRANSIT frames", "seeds": list(SEEDS), "anfis_sha256": sha(ANFIS), "rssm_sha256": sha(RSSM),
                      "env": {k: os.environ[k] for k in ("CAM45_PRED_ERROR_HIGH", "CAM45_PRED_ERROR_CRITICAL", "CAM45_ALPHA_X3_SPIKE_HARD")},
                      "percentile": "numpy linear", "kl_frames": "TRANSIT frames after the first frame of the episode"}}
    (P / "reports/abl_calib.json").write_text(json.dumps(out, indent=1))
    print(f"wrote reports/abl_calib.json and reports/abl_bank.npy (sha256 {out['bank_sha256']})")
    return 0


if __name__ == "__main__":
    sys.exit(bank_only() if sys.argv[1:] == ["--bank-only"] else main() if not sys.argv[1:] else __doc__)
