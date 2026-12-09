#!/usr/bin/env python3
"""Rule table of the Module 3 ANFIS for the thesis appendix.

  anfis_rules.py <anfis .pt>   writes reports/anfis_rules.json

Per rule: Gaussian centre and width per input, linear consequent, a linguistic
label read from the centre's position in the fit domain, the sigmoid of the
consequent at the centre clipped to the domain, and the share of a 201x201
grid on which the rule has the largest firing strength. Also the fit error of
the ANFIS against its target alpha* on the same grid.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

K, X = 10.0, 0.124703
EMAX, XMAX = K / 0.8, 0.15 * X / 0.05  # fit domain of scripts/retrain_anfis_kx_c4.py scaled by K/0.8 and X/0.05


def label(v, m):
    if v < 0:
        return "low (centre below the domain)"
    if v > m:
        return "high (centre above the domain)"
    return ("low", "medium", "high")[min(2, int(3 * v / m))]


def band(a):
    return "Safe" if a < 0.2 else "Caution" if a < 0.5 else "High" if a < 0.8 else "Critical"


def main(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["anfis_state_dict"]
    c = sd["centers"].numpy().astype(float)
    w = np.clip(np.exp(sd["log_widths"].numpy().astype(float)), 1e-3, None)  # as class ANFIS of camera_detect_c4.py
    b = sd["consequents"].numpy().astype(float)
    g = np.stack(np.meshgrid(np.linspace(0, EMAX, 201), np.linspace(0, XMAX, 201)), -1).reshape(-1, 2)
    mu = np.exp(-0.5 * ((g[:, None, :] - c[None]) / w[None]) ** 2).prod(-1)
    wn = mu / (mu.sum(-1, keepdims=True) + 1e-8)
    f = g[:, None, 0] * b[None, :, 0] + g[:, None, 1] * b[None, :, 1] + b[None, :, 2]
    alpha = 1 / (1 + np.exp(-(wn * f).sum(-1)))
    err = alpha - np.clip(g[:, 0] / K + g[:, 1] / X, 0, 1)
    dom = np.bincount(mu.argmax(-1), minlength=len(c)) / len(g)
    rules = []
    for i in range(len(c)):
        u = np.clip(c[i], [0, 0], [EMAX, XMAX])
        ai = float(1 / (1 + np.exp(-(b[i, 0] * u[0] + b[i, 1] * u[1] + b[i, 2]))))
        rules.append({"rule": i + 1, "e_centre": c[i, 0], "e_width": w[i, 0], "e_label": label(c[i, 0], EMAX),
                      "x3_centre": c[i, 1], "x3_width": w[i, 1], "x3_label": label(c[i, 1], XMAX),
                      "b_e": b[i, 0], "b_x3": b[i, 1], "b_0": b[i, 2], "alpha_at_centre": ai, "band": band(ai),
                      "dominant_share": float(dom[i])})
    a2 = alpha.reshape(201, 201)  # [x3 index, e index] (meshgrid xy)
    de, dx = np.diff(a2, axis=1), np.diff(a2, axis=0)
    lo_e, lo_x = a2[:, :-1] < 0.95, a2[:-1, :] < 0.95
    bands = lambda v: np.digitize(v, [0.2, 0.5, 0.8])
    t = np.clip(g[:, 0] / K + g[:, 1] / X, 0, 1)
    mono = {"min_step_e_below_095": float(de[lo_e].min()), "min_step_x3_below_095": float(dx[lo_x].min()),
            "max_drop_at_or_above_095": float(max(0.0, -de[~lo_e].min(), -dx[~lo_x].min())),
            "share_at_or_above_095": float((alpha >= 0.95).mean())}
    i = int(np.abs(err).argmax())
    out = {"checkpoint": str(path), "target_fn": ck.get("target_fn"), "domain": {"e": [0, EMAX], "x3_std": [0, XMAX]},
           "grid": "201x201", "rules": rules,
           "fit": {"rmse": float(np.sqrt((err ** 2).mean())), "max_abs": float(np.abs(err).max()),
                   "mean_abs": float(np.abs(err).mean()),
                   "argmax": {"e": float(g[i, 0]), "x3_std": float(g[i, 1]), "alpha": float(alpha[i]), "alpha_star": float(t[i])},
                   "band_agreement": float((bands(alpha) == bands(t)).mean())},
           "monotone": mono}
    Path(__file__).resolve().parents[1].joinpath("reports", "anfis_rules.json").write_text(json.dumps(out, indent=1))
    return out


def _check():
    assert label(-1, 1).startswith("low") and label(2, 1).startswith("high") and label(0.5, 1) == "medium" and label(1, 1) == "high"
    assert band(0.1) == "Safe" and band(0.2) == "Caution" and band(0.8) == "Critical"


if __name__ == "__main__":
    _check()
    o = main(sys.argv[1])
    for r in o["rules"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(o["fit"])
    print(o["monotone"])
