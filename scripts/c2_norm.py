#!/usr/bin/env python3
"""C2 (review check): does the missing ImageNet mean/std normalisation matter? Offline, on the frames of results/img/c2_c_jerky.

  c2_norm.py   writes reports/c2_norm.json

For every frame the saved encoder crop (140 x 140, PNG, lossless; frame 0 is the full image, cropped here with the same box)
is encoded by the same ONNX DINOv2 twice: as used ([0,1]) and with the ImageNet mean/std of the reference DINOv2 transforms.
  - check: the [0,1] embedding must equal the embedding logged online (phase_train/ep*_emb.npy)
  - embedding change: cosine similarity and relative L2 distance between the two inputs
  - RSSM (unchanged, trained on [0,1] embeddings): per-step KL for both inputs with the same joints and the same sampling
    noise (torch seed 0 per episode); alpha = ANFIS(kl, x3_std) x ramp as camera_detect_c4.py, without the prediction
    floor; first gate opening (enter 0.20, exit 0.12) in TRANSIT
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from score_f import P

sys.path[:0] = [str(P), str(P / "rssm"), str(P / "webots/controllers/camera_detect_c4")]
from components import RSSMModel  # noqa: E402
from phase2_2_pipeline import kl_divergence  # noqa: E402
from utils.camera45_geometry import crop_resize_rgb, normalize_chw  # noqa: E402

CELL = P / "results/img/c2_c_jerky"
BOX, SIZE = (109, 80, 549, 520), 140
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
BYPASS, RAMP, WIN = 0.65, 100.0, 10


def load():
    onnx = P / "models/encoder" / f"dinov2_small_fixed_cls{SIZE}.onnx"  # as camera_detect_c4.py (_CODE_DIR/models/encoder)
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    ck = torch.load(P / "models/rssm/rssm_c4.pt", map_location="cpu")
    rssm = RSSMModel(action_dim=ck.get("config", {}).get("action_dim", 6))
    rssm.load_state_dict(ck["model_state_dict"])
    rssm.eval()
    ack = torch.load(P / "models/anfis/dev/anfis_kx_k10_x0.124703.pt", map_location="cpu")
    return sess, rssm, ack


def anfis(ack, kl: float, x3s: float) -> float:
    s = ack["anfis_state_dict"]
    c, w, q = s["centers"], torch.exp(s["log_widths"]).clamp(min=1e-3), s["consequents"]
    x = torch.tensor([kl, x3s], dtype=torch.float32)
    mu = torch.exp(-0.5 * ((x - c) / w).pow(2)).prod(-1)
    f = (torch.cat([x, torch.ones(1)]) * q).sum(-1)
    return float(torch.sigmoid((mu / (mu.sum() + 1e-8) * f).sum()))


def first_open(alpha: list):
    on = False
    for k, a in enumerate(alpha):
        on = (a >= 0.20) if not on else (a > 0.12)
        if on:
            return k
    return None


def episode(sess, rssm, ack, e: int) -> dict:
    d = CELL / "phase_train"
    logged = np.load(d / f"ep{e:04d}_emb.npy")
    joints, x3 = np.load(d / f"ep{e:04d}_joints.npy"), np.load(d / f"ep{e:04d}_x3.npy")
    phases = (d / f"ep{e:04d}_phases.txt").read_text().split()
    name = sess.get_inputs()[0].name
    E = {"01": [], "imagenet": []}
    for k in range(len(logged)):
        img = cv2.cvtColor(cv2.imread(str(CELL / "img" / f"ep{e:04d}_f{k:04d}.png")), cv2.COLOR_BGR2RGB)
        crop = crop_resize_rgb(img, BOX, SIZE) if k == 0 else img
        x01 = normalize_chw(crop)
        xin = ((x01[0].transpose(1, 2, 0) - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        E["01"].append(sess.run(None, {name: x01})[0].reshape(-1))
        E["imagenet"].append(sess.run(None, {name: xin})[0].reshape(-1))
    A, B = np.array(E["01"]), np.array(E["imagenet"])
    cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))
    out = {"frames": len(A), "max_abs_diff_vs_logged": float(np.abs(A - logged).max()),
           "cosine": {"median": float(np.median(cos)), "min": float(cos.min())},
           "rel_l2": float(np.median(np.linalg.norm(A - B, axis=1) / np.linalg.norm(A, axis=1)))}
    tr = [i for i, p in enumerate(phases) if p == "TRANSIT"]
    for key, emb in (("01", A), ("imagenet", B)):
        torch.manual_seed(0)
        state = rssm.dynamics.init_state(batch_size=1, device=torch.device("cpu"))
        kl = [0.0]
        with torch.no_grad():
            for t in range(1, len(emb)):
                o = rssm.forward_step(state, torch.tensor(joints[t - 1:t], dtype=torch.float32), torch.tensor(emb[t:t + 1], dtype=torch.float32))
                state = o["post_state"]
                kl.append(kl_divergence(o["post_stats"]["mean"], o["post_stats"]["std"], o["prior_stats"]["mean"], o["prior_stats"]["std"]).item())
        alpha, win = [], []
        for k, t in enumerate(tr, 1):
            win = (win + [float(x3[t])])[-WIN:]
            x3s = float(np.std(win)) if len(win) >= 2 else 0.0
            alpha.append(anfis(ack, kl[t], x3s) * (1.0 if kl[t] >= BYPASS else min(1.0, k / RAMP)))
        out[key] = {"kl_transit_median": float(np.median([kl[t] for t in tr])), "alpha_transit_median": float(np.median(alpha)),
                    "first_open_step": first_open(alpha)}
    return out


if __name__ == "__main__":
    sess, rssm, ack = load()
    eps = sorted(int(f.name[2:6]) for f in (CELL / "phase_train").glob("ep*_emb.npy"))
    per = {e: episode(sess, rssm, ack, e) for e in eps if e > 0}
    v = list(per.values())
    res = {"source": "results/img/c2_c_jerky (seed 61, no intervention, jerky), crops saved by camera_detect_img", "per_episode": per,
           "pooled": {"episodes": len(v), "max_abs_diff_vs_logged": max(x["max_abs_diff_vs_logged"] for x in v),
                      "cosine_median": float(np.median([x["cosine"]["median"] for x in v])), "cosine_min": min(x["cosine"]["min"] for x in v),
                      "rel_l2_median": float(np.median([x["rel_l2"] for x in v])),
                      **{f"{k}_{m}": float(np.median([x[k][m] for x in v])) for k in ("01", "imagenet") for m in ("kl_transit_median", "alpha_transit_median")},
                      "opened_01": sum(x["01"]["first_open_step"] is not None for x in v),
                      "opened_imagenet": sum(x["imagenet"]["first_open_step"] is not None for x in v)}}
    (P / "reports/c2_norm.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["pooled"], indent=1))
