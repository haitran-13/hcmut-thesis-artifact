#!/usr/bin/env python3
"""Per-frame alpha of camera_detect_c4.py (lines 517-600) for appendix A8/A8.1 of the preregistration.

  full : ANFIS([KL, x3_std]) x ramp (ramp skipped when KL >= 0.65), spike rule, max with the prediction-error floor p_t. Same as camera_detect_c4.
  noM2 : no RSSM. r~ = a * r + b replaces KL in the ANFIS input and in the 0.65 ramp condition, r = L2 distance to the nearest bank embedding.
         No p_t floor. ANFIS, x3_std, ramp and spike rule kept.
  noM3 : alpha = 1 when KL >= tau, else 0. No ANFIS, x3_std, ramp, spike rule or p_t floor.
alpha = 0 outside TRANSIT and on the first frame of an episode, as camera_detect_c4. No torch seed is set here (A8.1).
Constants read the same env vars, with the same defaults, as camera_detect_c4.

  python3 abl_core.py     selftest
"""
import collections
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_P = Path(__file__).resolve().parents[3]
for _p in (str(_P), str(_P / "rssm")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from phase2_2_pipeline import kl_divergence  # noqa: E402

MODES = ("full", "noM2", "noM3")
N_PREDICT = int(os.environ.get("CAM45_N_PREDICT", "20"))
PRED_HIGH = float(os.environ.get("CAM45_PRED_ERROR_HIGH", "7.0"))
PRED_CRIT = float(os.environ.get("CAM45_PRED_ERROR_CRITICAL", "12.0"))
PRED_MIN = int(os.environ.get("CAM45_PRED_MIN_TRANSIT", "30"))
TRANSIT_POSE = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
X3_MAX = 0.08
X3_WINDOW = int(os.environ.get("CAM45_X3_STD_WINDOW", "10"))
BYPASS = float(os.environ.get("CAM45_ALPHA_CONF_KL_BYPASS", "0.65"))
RAMP = float(os.environ.get("CAM45_ALPHA_CONF_RAMP_STEPS", "100"))
SPIKE = float(os.environ.get("CAM45_ALPHA_X3_SPIKE_HARD", "0.15"))


class ANFIS(nn.Module):
    """Copy of camera_detect_c4.ANFIS, for offline use (calib_abl.py, selftest)."""
    def __init__(self, n_features: int = 5, n_rules: int = 8):
        super().__init__()
        self.n_features = n_features
        self.n_rules = n_rules
        self.centers = nn.Parameter(torch.randn(n_rules, n_features))
        self.log_widths = nn.Parameter(torch.zeros(n_rules, n_features))
        self.consequents = nn.Parameter(torch.zeros(n_rules, n_features + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        widths = torch.exp(self.log_widths).clamp(min=1e-3)
        diff = x.unsqueeze(1) - self.centers.unsqueeze(0)
        mu = torch.exp(-0.5 * (diff / widths.unsqueeze(0)).pow(2))
        w = mu.prod(dim=-1)
        w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-8)
        x_aug = torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], dim=-1)
        f = (x_aug.unsqueeze(1) * self.consequents.unsqueeze(0)).sum(dim=-1)
        return (w_norm * f).sum(dim=-1)


class Alpha:
    """One instance per run. reset() on every episode change, step() on every camera frame."""
    def __init__(self, mode: str, anfis=None, rssm=None, bank=None, a: float = 1.0, b: float = 0.0, tau: float | None = None):
        if mode not in MODES:
            raise ValueError(f"mode {mode!r} not in {MODES}")
        self.mode, self.anfis, self.rssm, self.bank, self.a, self.b, self.tau = mode, anfis, rssm, bank, a, b, tau
        self.prev_phase = ""
        self.reset()

    def reset(self) -> None:
        self.state = self.rssm.dynamics.init_state(batch_size=1, device=torch.device("cpu")) if self.rssm is not None else None
        self.prev, self.k, self.pred, self.e, self.x3_std = None, 0, {}, 0.0, 0.0
        self.x3q = collections.deque(maxlen=max(2, X3_WINDOW))

    def step(self, emb: np.ndarray, joints, phase: str, x3_raw: float, episode: int) -> float:
        if self.prev_phase == "TRANSIT" and phase != "TRANSIT" and episode > 0:  # TRANSIT end, camera_detect_c4.py:517-526
            self.pred, self.k = {}, 0
            self.x3q.clear()
        self.prev_phase = phase
        alpha, self.e = 0.0, 0.0
        if episode >= 0 and self.prev is not None:
            if self.mode != "noM2":
                with torch.no_grad():
                    out = self.rssm.forward_step(self.state, torch.tensor(self.prev, dtype=torch.float32).unsqueeze(0),
                                                 torch.from_numpy(emb.astype(np.float32)).unsqueeze(0))
                self.state = out["post_state"]
                self.e = kl_divergence(out["post_stats"]["mean"], out["post_stats"]["std"],
                                       out["prior_stats"]["mean"], out["prior_stats"]["std"]).item()
            if phase == "TRANSIT":
                self.k += 1
                alpha = self._transit(emb, x3_raw)
            else:
                self.x3_std, self.k = 0.0, 0
                self.x3q.clear()
        self.prev = joints
        return alpha

    def _transit(self, emb: np.ndarray, x3_raw: float) -> float:
        if self.mode == "noM3":
            return float(self.e >= self.tau)
        self.x3q.append(x3_raw)
        self.x3_std = float(np.std(list(self.x3q))) if len(self.x3q) >= 2 else 0.0
        if self.mode == "noM2":
            self.e = self.a * float(np.linalg.norm(self.bank - emb, axis=1).min()) + self.b
        with torch.no_grad():
            raw = float(torch.sigmoid(self.anfis(torch.from_numpy(np.array([self.e, self.x3_std], dtype=np.float32)).unsqueeze(0))).item())
        alpha = raw * (min(1.0, self.k / RAMP) if self.e < BYPASS else 1.0)
        if float(np.clip(x3_raw / X3_MAX, 0.0, 1.0)) > SPIKE:
            alpha = max(alpha, 1.0)
        if self.mode == "full" and self.k >= PRED_MIN:
            alpha = max(alpha, self._floor(emb))
        return alpha

    def _floor(self, emb: np.ndarray) -> float:
        """p_t: decode the N-step prior-mean rollout from now; compare the one made N steps ago with this frame."""
        with torch.no_grad():
            d, z = self.state.deter, self.state.stoch
            act = torch.tensor(TRANSIT_POSE, dtype=torch.float32).unsqueeze(0)
            for _ in range(N_PREDICT):
                d = self.rssm.dynamics.rnn(torch.cat([z, act], dim=-1), d)
                p = self.rssm.dynamics.prior_head(d)
                z = p[:, : p.shape[-1] // 2]
            self.pred[self.k + N_PREDICT] = self.rssm.decoder(type("S", (), {"deter": d, "stoch": z})()).squeeze(0).numpy()
        if self.k not in self.pred:
            return 0.0
        err = float(np.linalg.norm(emb - self.pred.pop(self.k)))
        return 1.0 if err >= PRED_CRIT else 0.7 if err >= PRED_HIGH else 0.0


def load_anfis(path) -> ANFIS:
    ck = torch.load(path, map_location="cpu")
    m = ANFIS(n_features=ck["anfis_config"]["n_features"], n_rules=ck["anfis_config"]["n_rules"])
    m.load_state_dict(ck["anfis_state_dict"])
    return m.eval()


def load_rssm(path):
    from components import RSSMModel
    ck = torch.load(path, map_location="cpu")
    m = RSSMModel(action_dim=ck.get("config", {}).get("action_dim", 6))
    m.load_state_dict(ck["model_state_dict"])
    return m.eval()


def _selftest() -> None:
    anfis = load_anfis(_P / "models/anfis/dev/anfis_kx_k10_x0.124703.pt")
    rssm = load_rssm(_P / "models/rssm/rssm_c4.pt")
    f = lambda e, s: float(torch.sigmoid(anfis(torch.tensor([[e, s]], dtype=torch.float32))).item())
    rng = np.random.default_rng(0)
    T, ph = 60, ["HOME"] * 5 + ["TRANSIT"] * 50 + ["PLACE"] * 5
    emb, jnt, x3 = rng.normal(size=(T, 384)).astype(np.float32), rng.normal(size=(T, 6)).astype(np.float32), rng.uniform(0, 0.01, T)  # x3_motion < 0.15: spike rule off with the default threshold

    def run(core, ep=1):
        core.reset()
        out, es = [], []
        for t in range(T):
            out.append(core.step(emb[t], list(jnt[t]), ph[t], float(x3[t]), ep))
            es.append(core.e)
        return np.array(out), np.array(es)

    # noM3: binary, exactly KL >= tau inside TRANSIT, 0 outside
    torch.manual_seed(1)
    a3, kl = run(Alpha("noM3", rssm=rssm, tau=0.5))
    tr = np.array(ph) == "TRANSIT"
    assert set(np.unique(a3)) <= {0.0, 1.0} and (a3[~tr] == 0).all() and (a3[tr] == (kl[tr] >= 0.5)).all() and a3[0] == 0
    torch.manual_seed(1)
    assert (run(Alpha("noM3", rssm=rssm, tau=1e9))[0] == 0).all() and (run(Alpha("noM3", rssm=rssm, tau=-1.0))[0] == tr).all()
    # noM2: no RSSM; bank holding every frame gives r = 0, so r~ = b; ramp below 0.65, no ramp from 0.65 up
    for b in (0.3, 0.9):
        a2, e2 = run(Alpha("noM2", anfis=anfis, bank=emb, a=2.0, b=b))
        q, want = collections.deque(maxlen=10), []
        for k, t in enumerate(np.flatnonzero(tr), 1):
            q.append(float(x3[t]))
            want.append(f(b, float(np.std(list(q)))) * (min(1.0, k / RAMP) if b < BYPASS else 1.0))
        assert np.allclose(a2[tr], want, atol=1e-7) and (a2[~tr] == 0).all() and np.allclose(e2[tr], b)
    a2, e2 = run(Alpha("noM2", anfis=anfis, bank=emb[:1] + 1.0, a=2.0, b=0.1))  # distance to a single bank row
    assert np.allclose(e2[tr], 2.0 * np.linalg.norm(emb[tr] - emb[0] - 1.0, axis=1) + 0.1, rtol=1e-5)
    x3[30] = 0.02  # x3_motion 0.25 > SPIKE (default 0.15; the runner sets 1.0, which never fires)
    assert (run(Alpha("noM2", anfis=anfis, bank=emb, a=2.0, b=0.3))[0][30] == 1.0) == (SPIKE < 0.25) and run(Alpha("noM3", rssm=rssm, tau=1e9))[0][30] == 0.0
    x3[30] = 0.005
    # full: with the floor out of reach it is ANFIS(KL, x3_std) x ramp; the floor only raises alpha
    torch.manual_seed(2)
    af, kf = run(Alpha("full", anfis=anfis, rssm=rssm))
    torch.manual_seed(2)
    a3, k3 = run(Alpha("noM3", rssm=rssm, tau=0.5))
    assert np.allclose(kf, k3), "KL of full and noM3 differ under the same seed"
    q, base = collections.deque(maxlen=10), []
    for k, t in enumerate(np.flatnonzero(tr), 1):
        q.append(float(x3[t]))
        base.append(f(kf[t], float(np.std(list(q)))) * (min(1.0, k / RAMP) if kf[t] < BYPASS else 1.0))
    assert (af[tr] >= np.array(base) - 1e-7).all() and np.allclose(af[tr][:PRED_MIN - 1], base[:PRED_MIN - 1], atol=1e-7) and (af[~tr] == 0).all()
    # episode reset: first frame of an episode has no previous joints, ep -1 and ep0 TRANSIT end handled as the controller
    core = Alpha("noM3", rssm=rssm, tau=-1.0)
    assert core.step(emb[10], list(jnt[10]), "TRANSIT", 0.0, 3) == 0.0 and core.step(emb[11], list(jnt[11]), "TRANSIT", 0.0, 3) == 1.0
    core.reset()
    assert core.step(emb[12], list(jnt[12]), "TRANSIT", 0.0, 4) == 0.0 and core.step(emb[12], list(jnt[12]), "TRANSIT", 0.0, -1) == 0.0
    try:
        Alpha("on")
        raise AssertionError("bad mode accepted")
    except ValueError:
        pass
    print("abl_core selftest OK (noM3 binary at tau, noM2 nearest-bank distance and ramp, full = ANFIS x ramp before the floor, resets, bad mode)")


if __name__ == "__main__":
    _selftest()
