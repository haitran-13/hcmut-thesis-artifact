#!/usr/bin/env python3
"""Appendix A9 of the preregistration: D of the jerr variant, offline, no Webots. Writes reports/abl2_calib.json.

  a. d = ||q - q_nom(k)|| of abl2_core.Alpha("jerr") on dev c/nominal (seed 61), ep1-ep20, fed as the controller (raw joints, held phase and
     held joints from abl2_core.Hold), taken on the frames whose phase (a bad phase read takes the last good phase, as the core) is TRANSIT
     and whose raw joints pass abl2_core.valid_joints. On those frames it must equal the direct formula on the raw joints with its own k
     (same phase rule: a bad phase read inside TRANSIT does not reset k; d does not depend on the RSSM noise), and the core k must equal
     that k (a TRANSIT frame without a core d, e.g. the first frame of an episode, stops the calibration).
  b. D = P99(d) / 0.20 (numpy linear percentile), so the gate opens at the nominal P99.
  c. Description only: share of TRANSIT frames with jerr alpha >= 0.20 and >= 0.90 (and mean alpha) per fault of dev c.
Exit 1, nothing written, when a check fails.

  calib_abl2.py
  calib_abl2.py selftest    synthetic episodes: TRANSIT, UNKNOWN, TRANSIT passes; a TRANSIT first frame is reported
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "webots/controllers/camera_detect_abl2"))
import abl2_core  # noqa: E402
import torch  # noqa: E402
from calib_abl import DEV, EPS, RSSM, episode, stats  # noqa: E402
from score_f import DEV_FAULTS  # noqa: E402

GATE = 0.20


def replay(core, f: str, load=episode):
    """alpha, core d and direct d on the TRANSIT frames with valid raw joints of ep1-ep20 (concatenated), and the frames whose core k differs."""
    hold, al, ds, direct, bad = abl2_core.Hold(), [], [], [], []
    for e in EPS:
        emb, jnt, ph, x3, _ = load(f, e)
        core.reset()
        k, last = 0, ""
        for t in range(len(emb)):
            q = list(jnt[t])
            p, ok = hold.phase(str(ph[t]))
            a = core.step(emb[t], q, p, float(x3[t]), e, held=not ok, q=hold.joints(q)[0])
            if ph[t] not in ("", "UNKNOWN"):
                last = ph[t]
            k = k + 1 if last == "TRANSIT" else 0
            if not k or not abl2_core.valid_joints(q):
                continue
            if core.k != k:
                bad.append(f"{f} ep{e} frame {t}")
            al.append(a)
            ds.append(core.d)
            direct.append(np.linalg.norm(np.asarray(q, float) - core.q_nom[min(k - 1, len(core.q_nom) - 1)]))
    return np.array(al), np.array(ds), np.array(direct), bad


def selftest() -> None:
    rng = np.random.default_rng(0)
    q_nom = rng.normal(size=(30, 6))
    core = abl2_core.Alpha("jerr", rssm=abl2_core.abl_core.load_rssm(RSSM), q_nom=q_nom, D=1.0)
    ph = np.array(["HOME"] * 3 + ["TRANSIT"] * 10 + ["UNKNOWN"] + ["TRANSIT"] * 10 + ["PLACE"] * 3)
    jnt = rng.normal(size=(len(ph), 6))
    jnt[20] = np.nan
    load = lambda f, e: (rng.normal(size=(len(ph), 384)).astype(np.float32), jnt, ph, np.zeros(len(ph)), None)
    with contextlib.redirect_stdout(io.StringIO()):
        _, d, direct, bad = replay(core, "syn", load)
    assert not bad and len(d) == 20 * len(EPS) and np.allclose(d, direct, atol=1e-9), (bad[:3], len(d))
    ph0 = ph.copy()
    ph0[0] = "TRANSIT"
    with contextlib.redirect_stdout(io.StringIO()):
        bad = replay(core, "syn", lambda f, e: load(f, e)[:2] + (ph0,) + load(f, e)[3:])[3]
    assert bad[:2] == ["syn ep1 frame 0", "syn ep2 frame 0"], bad[:3]
    print("calib_abl2 selftest OK (TRANSIT, UNKNOWN, TRANSIT keeps k and matches the direct d; NaN joint row left out; TRANSIT first frame reported)")


def main() -> int:
    sha = lambda b: hashlib.sha256(b).hexdigest()
    q_nom_path = P / "q_nom.npy"
    q_nom, rssm = np.load(q_nom_path), abl2_core.abl_core.load_rssm(RSSM)
    torch.manual_seed(0)
    core = abl2_core.Alpha("jerr", rssm=rssm, q_nom=q_nom, D=1.0)
    _, d, direct, bad = replay(core, "nominal")
    fails = [f"TRANSIT frames without a core d (core k differs from the raw k): {len(bad)}, first {bad[:3]}"] if bad else []
    if np.abs(d - direct).max() > 1e-9:
        fails.append(f"replayed d differs from the direct formula by {np.abs(d - direct).max():.3g}")
    if fails:
        print(f"STOP: {fails}; nothing written")
        return 1
    p99 = float(np.percentile(d, 99))
    D = p99 / GATE
    data = hashlib.sha256()
    for e in EPS:
        s = DEV / "nominal/phase_train" / f"ep{e:04d}"
        data.update(Path(f"{s}_joints.npy").read_bytes())
        data.update(Path(f"{s}_phases.txt").read_bytes())
    core.D = D
    look = {}
    for f in DEV_FAULTS:
        a, _, _, bad = replay(core, f)
        if bad:
            print(f"STOP: TRANSIT frames without a core d in {f}: {len(bad)}, first {bad[:3]}; nothing written")
            return 1
        look[f] = {**stats(a), "frames": len(a)}
    print(f"d on dev c/nominal TRANSIT: frames {len(d)} median {np.median(d):.6f} P99 {p99:.6f} max {d.max():.6f}; D = P99 / {GATE} = {D:.6f}")
    print(f"{'fault':10s} {'frames':>6s} {'mean':>7s} {'ge_020':>7s} {'ge_090':>7s}")
    for f, v in look.items():
        print(f"{f:10s} {v['frames']:6d} {v['mean']:7.4f} {v['ge_020']:7.4f} {v['ge_090']:7.4f}")
    out = {"D": D, "p99_d": p99, "gate": GATE, "frames": len(d), "d_median": float(np.median(d)), "d_max": float(d.max()),
           "data_sha256": data.hexdigest(), "q_nom_sha256": sha(q_nom_path.read_bytes()), "look_jerr_dev_c": look,
           "source": {"dev": "results/dev/c/nominal, seed 61, ep1-ep20, frames whose phase (bad read: last good phase) is TRANSIT and raw joints pass abl2_core.valid_joints", "data_sha256": "sha256 over ep0001..ep0020 joints.npy then phases.txt bytes, in order",
                      "percentile": "numpy linear", "k": "TRANSIT frame index from 0, q_nom row held at the last (pw_core.nom)",
                      "read_errors": "core fed as the controller (raw joints, Hold phase and joints); direct d on raw joints, k with the core phase rule"}}
    (P / "reports/abl2_calib.json").write_text(json.dumps(out, indent=1))
    print(f"wrote reports/abl2_calib.json (sha256 {sha((P / 'reports/abl2_calib.json').read_bytes())})")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
        sys.exit(0)
    sys.exit(main() if not sys.argv[1:] else __doc__)
