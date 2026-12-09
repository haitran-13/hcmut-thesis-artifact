#!/usr/bin/env python3
"""Per-frame alpha for appendix A9 of the preregistration, on top of abl_core.Alpha (A8, mode full).

  astar : the full alpha of camera_detect_c4 with ANFIS replaced by its own fit target clip(KL/10 + x3_std/0.124703, 0, 1)
          (target_fn of models/anfis/dev/anfis_kx_k10_x0.124703.pt). Ramp, 0.65 bypass, spike rule and p_t floor kept.
  jerr  : alpha = clip(||q_t - q_nom(k)|| / D, 0, 1) in TRANSIT, k the TRANSIT step (0 on the first TRANSIT frame, held at the last row
          as pw_core.nom). No KL, x3, ramp or floor. The RSSM still runs (KL is logged), so run time stays as the full system.
alpha = 0 outside TRANSIT and on the first frame of an episode, as abl_core. No torch seed is set here (A8.1).
valid_joints: length 6, finite, not all 0. Hold: last good joints (not valid_joints; a row with NaN/inf of any length is also counted as
nonfinite) and phase (bad: '' or 'UNKNOWN') of camera_detect_abl2, with per-episode error counts. Before the first good value of the run:
the raw value is returned and a warning is logged once (without the value). Alpha.step takes the raw joints (RSSM action, KL, x3, p_t as
camera_detect_c4) and the held joints q only for the jerr d. step(..., held=True) (phase read failed, held phase given): the frame runs as
usual (k, RSSM, p_t, x3) and only its alpha is forced to 0, so alpha = 0 on a held frame at the TRANSIT end and the next real phase resets
as in camera_detect_c4.

  python3 abl2_core.py     selftest
"""
import collections
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

_C = Path(__file__).resolve().parents[1]
for _p in (str(_C / "camera_detect_abl"), str(_C / "eval_ctrl_pw")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import abl_core  # noqa: E402
import pw_core  # noqa: E402

MODES = ("astar", "jerr")
K_KL, X_STD = 10.0, 0.124703  # target_fn of the ANFIS checkpoint


def valid_joints(q) -> bool:
    return len(q) == 6 and bool(np.isfinite(q).all()) and any(q)


class Hold:
    NAMES = ("joints", "nonfinite", "phase")

    def __init__(self):
        self.good, self.warned, self.errors = {}, set(), dict.fromkeys(self.NAMES, 0)

    def _hold(self, name: str, v, ok: bool):
        if ok:
            self.good[name] = v
            return v, True
        self.errors[name] += 1
        if name in self.good:
            return self.good[name], False
        if name not in self.warned:
            self.warned.add(name)
            print(f"[Cam45-ABL] no good {name} read yet, using the raw value", flush=True)
        return v, False

    def joints(self, q):
        if not np.isfinite(np.asarray(q, float)).all():
            self.errors["nonfinite"] += 1
        return self._hold("joints", q, valid_joints(q))

    def phase(self, p: str):
        return self._hold("phase", p, p not in ("", "UNKNOWN"))

    def line(self, ep: int) -> str:
        e, self.errors = self.errors, dict.fromkeys(self.NAMES, 0)
        return f"[Cam45-ABL] ep={ep} bad_joints={e['joints']} nonfinite_joints={e['nonfinite']} bad_phase={e['phase']}"


class Alpha(abl_core.Alpha):
    def __init__(self, mode: str, rssm=None, q_nom=None, D: float | None = None):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        super().__init__("full", rssm=rssm)
        self.abl2, self.q_nom, self.D, self.q = mode, q_nom, D, None

    def reset(self) -> None:
        super().reset()
        self.d = 0.0

    def step(self, emb, joints, phase, x3_raw, episode, held=False, q=None):
        self.q = joints if q is None else q
        alpha = super().step(emb, joints, phase, x3_raw, episode)
        return 0.0 if held else alpha

    def _transit(self, emb, x3_raw):
        if self.abl2 == "jerr":
            self.d = float(np.linalg.norm(np.asarray(self.q, float) - pw_core.nom(self.q_nom, self.k - 1)))
            return float(np.clip(self.d / self.D, 0.0, 1.0))
        # astar: abl_core.Alpha._transit, mode full, with sigmoid(ANFIS) replaced by the target
        self.x3q.append(x3_raw)
        self.x3_std = float(np.std(list(self.x3q))) if len(self.x3q) >= 2 else 0.0
        raw = float(np.clip(self.e / K_KL + self.x3_std / X_STD, 0.0, 1.0))
        alpha = raw * (min(1.0, self.k / abl_core.RAMP) if self.e < abl_core.BYPASS else 1.0)
        if float(np.clip(x3_raw / abl_core.X3_MAX, 0.0, 1.0)) > abl_core.SPIKE:
            alpha = max(alpha, 1.0)
        if self.k >= abl_core.PRED_MIN:
            alpha = max(alpha, self._floor(emb))
        return alpha


def _selftest() -> None:
    import torch
    P = abl_core._P
    anfis, rssm = abl_core.load_anfis(P / "models/anfis/dev/anfis_kx_k10_x0.124703.pt"), abl_core.load_rssm(P / "models/rssm/rssm_c4.pt")
    assert torch.load(P / "models/anfis/dev/anfis_kx_k10_x0.124703.pt", map_location="cpu")["target_fn"] == f"clip(kl/{K_KL} + x3_std/{X_STD}, 0.0, 1.0)"
    rng = np.random.default_rng(0)
    T, ph = 120, ["HOME"] * 5 + ["TRANSIT"] * 100 + ["PLACE"] * 15
    tr = np.array(ph) == "TRANSIT"
    emb, jnt, x3 = rng.normal(size=(T, 384)).astype(np.float32), rng.normal(size=(T, 6)), rng.uniform(0, 0.01, T)

    def run(core, ep=1, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        core.reset()
        out, es, ds = [], [], []
        for t in range(T):
            out.append(core.step(emb[t], list(jnt[t]), ph[t], float(x3[t]), ep))
            es.append(core.e)
            ds.append(core.d)
        return np.array(out), np.array(es), np.array(ds)

    # jerr: d against q_nom row (TRANSIT index), held at the last row; clip at D; 0 outside TRANSIT and on the episode's first frame
    q_nom = rng.normal(size=(65, 6))
    aj, _, dj = run(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0))
    i = np.minimum(np.arange(tr.sum()), 64)
    want = np.linalg.norm(jnt[tr] - q_nom[i], axis=1)
    assert np.allclose(dj[tr], want) and np.allclose(aj[tr], np.clip(want / 2.0, 0, 1)) and (aj[~tr] == 0).all()
    assert run(Alpha("jerr", rssm=rssm, q_nom=jnt[tr][:65], D=1.0))[0][tr][:65].max() == 0.0  # q on q_nom: alpha 0
    assert (run(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=1e-9))[0][tr] == 1.0).all()
    core = Alpha("jerr", rssm=rssm, q_nom=q_nom, D=1e-9)
    assert core.step(emb[10], list(jnt[10]), "TRANSIT", 0.0, 3) == 0.0 and core.step(emb[11], list(jnt[11]), "TRANSIT", 0.0, 3) == 1.0
    # astar: same KL draws as full; before the floor (k < 30) it is target x ramp; the floor only raises it; full = ANFIS x ramp on the same KL
    aa, ka, _ = run(Alpha("astar", rssm=rssm), seed=3)
    full = abl_core.Alpha("full", anfis=anfis, rssm=rssm)
    torch.manual_seed(3)
    full.reset()
    kf = []
    for t in range(T):
        full.step(emb[t], list(jnt[t]), ph[t], float(x3[t]), 1)
        kf.append(full.e)
    assert np.allclose(ka, kf), "KL of astar and full differ under the same seed"
    q, base = collections.deque(maxlen=10), []
    for k, t in enumerate(np.flatnonzero(tr), 1):
        q.append(float(x3[t]))
        base.append(min(1.0, max(0.0, ka[t] / 10 + float(np.std(list(q))) / 0.124703)) * (min(1.0, k / 100) if ka[t] < 0.65 else 1.0))
    base = np.array(base)
    m = abl_core.PRED_MIN - 1
    assert np.allclose(aa[tr][:m], base[:m], atol=1e-12) and (aa[tr] >= base - 1e-12).all() and (aa[~tr] == 0).all()
    assert np.all((aa >= 0) & (aa <= 1))
    def feed(core, jl, pl, seed=0):
        torch.manual_seed(seed)
        h, out, ks, preds, es = Hold(), [], [], [], []
        core.reset()
        for t in range(T):
            q = h.joints(jl[t])[0]
            p, ok = h.phase(pl[t])
            out.append(core.step(emb[t], jl[t], p, float(x3[t]), 1, held=not ok, q=q))
            ks.append(core.k)
            preds.append(sorted(core.pred))
            es.append(core.e)
        return np.array(out), np.array(ks), h, preds, np.array(es)

    J = [list(v) for v in jnt]
    clean, kc, _, _, _ = feed(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0), J, ph)
    t0 = 50
    i0 = int(tr[:t0].sum())
    for bad, nf in (([0.0] * 6, 0), ([float("nan")] + [0.1] * 5, 1), ([float("inf")] + [0.1] * 5, 1)):
        jl = list(J)
        jl[t0] = bad
        a, _, h, _, _ = feed(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0), jl, ph)
        assert h.errors["joints"] == 1 and h.errors["nonfinite"] == nf and np.isclose(a[t0], min(1.0, np.linalg.norm(jnt[t0 - 1] - q_nom[i0]) / 2.0)), (bad, a[t0])
        assert np.allclose(np.delete(a, t0), np.delete(clean, t0))
    h = Hold()
    for bad, nf in (([0.1, 0.2], 0), ([float("nan"), 0.2], 1), ([float("inf")] * 7, 1), ([], 0)):
        h.joints(list(J[0]))
        assert h.joints(bad) == (list(J[0]), False) and not valid_joints(bad)
        assert h.errors["nonfinite"] == nf, bad
        h.errors["nonfinite"] = 0
    jl = list(J)
    jl[t0] = [0.0] * 6
    _, _, _, _, ea = feed(Alpha("astar", rssm=rssm), jl, ph, seed=7)
    full = abl_core.Alpha("full", anfis=anfis, rssm=rssm)
    torch.manual_seed(7)
    full.reset()
    ef = []
    for t in range(T):
        full.step(emb[t], jl[t], ph[t], float(x3[t]), 1)
        ef.append(full.e)
    assert np.array_equal(ea, ef), "KL with a bad joint row differs from abl_core full fed the raw joints"
    end = int(np.flatnonzero(tr)[-1]) + 1
    for bad in ("", "UNKNOWN"):
        pl = list(ph)
        pl[t0] = bad
        a, k, h, _, _ = feed(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0), J, pl)
        assert h.errors["phase"] == 1 and a[t0] == 0.0 and (k == kc).all() and np.allclose(np.delete(a, t0), np.delete(clean, t0)), bad
        pl = list(ph)
        pl[end] = bad
        a, k, h, _, _ = feed(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0), J, pl)
        assert np.allclose(a[:end], clean[:end]) and (a[end:] == 0).all() and k[end] == kc[end - 1] + 1 and (k[end + 1:] == 0).all() and h.errors["phase"] == 1
    pl = list(ph)
    pl[t0] = ""
    ac, kac, _, pc, _ = feed(Alpha("astar", rssm=rssm), J, ph, seed=5)
    a, k, _, pr, _ = feed(Alpha("astar", rssm=rssm), J, pl, seed=5)
    assert a[t0] == 0.0 and (k == kac).all() and pr == pc and np.allclose(np.delete(a, t0), np.delete(ac, t0))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        a, _, h, _, _ = feed(Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0), [[float("nan")] * 6] + J[1:], [""] + ph[1:])
    assert h.errors == {"joints": 1, "nonfinite": 1, "phase": 1} and np.allclose(a, clean) and h.warned == {"joints", "phase"}
    assert "nan" not in buf.getvalue().lower() and buf.getvalue().count("no good") == 2, buf.getvalue()
    h = Hold()
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(3):
            h.joints([float("nan")] * 6)
        h.phase("")
        assert h.line(0) == "[Cam45-ABL] ep=0 bad_joints=3 nonfinite_joints=3 bad_phase=1"
        h.joints([float("inf")] * 2)
        assert h.line(1) == "[Cam45-ABL] ep=1 bad_joints=1 nonfinite_joints=1 bad_phase=0"
    core = Alpha("jerr", rssm=rssm, q_nom=q_nom, D=2.0)
    feed(core, J, ph)
    assert core.d > 0
    core.reset()
    assert core.d == 0.0
    for bad in ("full", "noM3", "on"):
        try:
            Alpha(bad)
            raise AssertionError(f"bad mode {bad} accepted")
        except ValueError:
            pass
    print("abl2_core selftest OK (jerr = ||q - q_nom(k)||/D clipped, held last row, 0 outside TRANSIT; astar = target x ramp before the floor, "
          "floor only raises, same KL as full; bad mode; Hold: joints 0/short/NaN/inf held, NaN/inf counted as nonfinite, warning without the value, "
          "phase '' mid TRANSIT: k steps, alpha 0, same p_t indices (astar); bad phase at the TRANSIT end: alpha 0 then reset; "
          "raw joints drive KL as abl_core full, nonfinite counted at any length, per-episode line resets the counts; reset sets d = 0)")


if __name__ == "__main__":
    _selftest()
