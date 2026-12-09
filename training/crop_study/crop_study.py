#!/usr/bin/env python3
"""Crop study: what the DINOv2 crop sees during TRANSIT, and which crop would see the faults.

Input : Code/results/crop_study/manifest.tsv, written by
        CAM45_FRAME_DUMP=1 COLLECT_OUT=Code/results/crop_study bash Code/scripts/collect_proprio_data.sh 3 <scenarios>
        (full 640x640 frame of every camera step in <log_root>/on/phase_train/frames/).
Output: figures + crop_study.json in --out.

Offline diagnostic only (no RSSM/ANFIS, 3 episodes per scenario): it shows where in the image the
faults change pixels and whether frozen DINOv2 CLS embeddings of a crop separate faults from nominal.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from utils.camera45_geometry import clamp_crop_box, crop_resize_rgb, normalize_chw  # noqa: E402

ENC = 140
W = H = 640
DIFF_THR = 30          # grey-level change counted as "pixel changed"
CONVEYOR_Y0 = 520      # front conveyor (can queue) band starts here in the 640x640 frame (visual check)
FRAME_RE = re.compile(r"ep(\d{4})_(\d{4})_(\w+)\.png")


def load_episodes(log_root: Path) -> dict[int, list[tuple[str, Path]]]:
    eps: dict[int, list[tuple[str, Path]]] = {}
    for p in sorted((log_root / "on" / "phase_train" / "frames").glob("ep*.png")):
        m = FRAME_RE.fullmatch(p.name)
        if m and int(m.group(1)) >= 1:  # ep0000 = warm-up
            eps.setdefault(int(m.group(1)), []).append((m.group(3), p))
    return eps


def transit_frames(frames: list[tuple[str, Path]]) -> list[np.ndarray]:
    return [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for ph, p in frames if ph == "TRANSIT"]


def square_box(mask: np.ndarray, pad: float = 0.08) -> tuple[int, int, int]:
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    size = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad))
    size = min(max(size, ENC), W)
    return int((x0 + x1) / 2), int((y0 + y1) / 2), size


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > DIFF_THR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO / "Code/results/crop_study/manifest.tsv")
    ap.add_argument("--out", type=Path, default=REPO / "Report/2026-10-26/crop_study")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    roots = {}
    for line in a.manifest.read_text().splitlines()[1:]:
        s, r = line.split("\t")
        roots[s] = (REPO / r) if not Path(r).is_absolute() else Path(r)
    data = {s: {e: transit_frames(f) for e, f in load_episodes(r).items()} for s, r in roots.items()}
    for s, eps in data.items():
        print(s, {e: len(v) for e, v in eps.items()})
    nom = list(data["nominal"].values())
    ref = nom[0]  # nominal is deterministic in the fixed scene; ep1 is the pixel reference

    def ref_at(t: int) -> np.ndarray:
        return ref[min(t, len(ref) - 1)]

    # 1) where the arm moves during nominal TRANSIT (union of 3-step frame differences)
    swept = np.zeros((H, W), bool)
    for ep in nom:
        for t in range(3, len(ep)):
            swept |= changed(ep[t], ep[t - 3])
    swept = cv2.morphologyEx(swept.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

    # 2) where faults differ from nominal at the same TRANSIT step (fault signal map), and nominal-vs-nominal noise
    sig = np.zeros((H, W), np.float64)
    per_scn = {}
    for s, eps in data.items():
        m = np.zeros((H, W), np.float64)
        n = 0
        for i, ep in enumerate(eps.values()):
            if s == "nominal" and i == 0:
                continue
            for t, f in enumerate(ep):
                m += changed(f, ref_at(t))
                n += 1
        per_scn[s] = m / max(n, 1)
        if s != "nominal":
            sig += per_scn[s]
    sig_mask = cv2.morphologyEx((sig > 0.02).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)

    crops = {
        "C0 current (112,555,224)": (112, 555, 224),
        "C1 fault-signal box": square_box(sig_mask),
        "C2 TRANSIT swept box": square_box(swept),
        "C3 full frame": (320, 320, 640),
        # largest square that ends above the conveyor band, centred on the arm's swept region
        "C4 arm box above conveyor": (int(np.nonzero(swept)[1].mean()), (CONVEYOR_Y0 - 440) + 220, 440),
    }
    boxes = {k: clamp_crop_box(cx, cy, sz, W, H) for k, (cx, cy, sz) in crops.items()}

    conveyor = np.zeros((H, W), bool)
    conveyor[CONVEYOR_Y0:, :] = True
    metrics = {}
    for k, (x0, y0, x1, y1) in boxes.items():
        inside = np.zeros((H, W), bool)
        inside[y0:y1, x0:x1] = True
        metrics[k] = {
            "box_xyxy": [x0, y0, x1, y1],
            "size_px": x1 - x0,
            "downscale_to_140": round((x1 - x0) / ENC, 2),
            "fault_signal_captured": round(float(sig[inside].sum() / sig.sum()), 3),
            "swept_arm_captured": round(float(swept[inside].sum() / swept.sum()), 3),
            "arm_share_of_crop": round(float(swept[inside].mean()), 3),
            "conveyor_share_of_crop": round(float(conveyor[inside].mean()), 3),
        }

    # 3) frozen DINOv2 CLS distance to the nominal mean at the same TRANSIT step, per crop
    sess = ort.InferenceSession(str(REPO / f"models/encoder/dinov2_small_fixed_cls{ENC}.onnx"),
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    def embed(frames, box):
        out = []
        for f in frames:
            e = sess.run(None, {iname: normalize_chw(crop_resize_rgb(f, box, ENC))})[0].reshape(-1)
            out.append(e / max(np.linalg.norm(e), 1e-6))
        return np.array(out)

    dino = {}
    curves = {}
    for k, box in boxes.items():
        emb = {s: [embed(ep, box) for ep in eps.values()] for s, eps in data.items()}
        L = max(len(e) for e in emb["nominal"])

        def nom_mean(excl=None):
            es = [e for i, e in enumerate(emb["nominal"]) if i != excl]
            return np.array([np.mean([e[min(t, len(e) - 1)] for e in es], 0) for t in range(L)])

        def dist(e, mu):
            return np.array([1 - float(e[t] @ mu[min(t, L - 1)] / np.linalg.norm(mu[min(t, L - 1)])) for t in range(len(e))])

        mu = nom_mean()
        nd = [dist(e, nom_mean(i)) for i, e in enumerate(emb["nominal"])]  # leave-one-out
        tau = max(float(d.max()) for d in nd)
        row = {"nominal_max_d": round(tau, 5)}
        curves[k] = {"nominal": nd}
        for s in data:
            if s == "nominal":
                continue
            ds = [dist(e, mu) for e in emb[s]]
            curves[k][s] = ds
            first = [int(np.argmax(d > tau)) if (d > tau).any() else None for d in ds]
            row[s] = {"max_d": round(float(np.mean([d.max() for d in ds])), 5),
                      "ratio_to_nominal": round(float(np.mean([d.max() for d in ds])) / max(tau, 1e-9), 1),
                      "first_step_above_nominal_max": first}
        dino[k] = row
        print(k, json.dumps(row))

    json.dump({"crops": metrics, "dino": dino,
               "episodes": {s: {str(e): len(v) for e, v in eps.items()} for s, eps in data.items()}},
              open(a.out / "crop_study.json", "w"), indent=1)

    # ---------- figures ----------
    colors = {k: c for k, c in zip(crops, ["red", "lime", "cyan", "yellow", "magenta"])}

    def draw_boxes(img, keys):
        img = img.copy()
        for k in keys:
            x0, y0, x1, y1 = boxes[k]
            c = tuple(int(255 * v) for v in matplotlib.colors.to_rgb(colors[k]))
            cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 3, y1 - 3), c, 4)
        return img

    ts = [0, len(ref) // 2, len(ref) - 1]
    # fig1: current crop on full frames and what the encoder receives
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for j, t in enumerate(ts):
        ax[0, j].imshow(draw_boxes(ref[t], [list(crops)[0]])); ax[0, j].set_title(f"nominal TRANSIT step {t}")
        ax[1, j].imshow(crop_resize_rgb(ref[t], boxes[list(crops)[0]], ENC)); ax[1, j].set_title("C0: encoder input 140x140")
    for x in ax.flat:
        x.axis("off")
    fig.tight_layout(); fig.savefig(a.out / "fig1_current_crop.png", dpi=90); plt.close(fig)

    # fig2: maps with candidate boxes
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    ax[0].imshow(draw_boxes(ref[len(ref) // 2], crops)); ax[0].set_title("Candidate crops (mid-TRANSIT frame)")
    ax[1].imshow(ref[len(ref) // 2]); ax[1].imshow(np.ma.masked_where(~swept, swept), cmap="cool", alpha=0.6)
    ax[1].set_title("Nominal TRANSIT: pixels where the arm moves")
    ax[2].imshow(ref[len(ref) // 2]); ax[2].imshow(np.ma.masked_where(sig < 0.005, sig), cmap="hot", alpha=0.7)
    ax[2].set_title("Fault signal: share of steps a fault differs from nominal")
    for x in ax:
        x.axis("off")
    handles = [matplotlib.patches.Patch(color=colors[k], label=k) for k in crops]
    fig.legend(handles=handles, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(a.out / "fig2_maps_and_crops.png", dpi=90); plt.close(fig)

    # fig3: encoder input per crop, nominal vs faults at the same step
    show = [s for s in ["nominal", "jerky", "vibration", "pause", "premature", "wrong_product"] if s in data]
    step = min(40, len(ref) - 1)
    fig, ax = plt.subplots(len(crops), len(show), figsize=(2.3 * len(show), 2.5 * len(crops)))
    for i, k in enumerate(crops):
        for j, s in enumerate(show):
            ep = list(data[s].values())[0]
            ax[i, j].imshow(crop_resize_rgb(ep[min(step, len(ep) - 1)], boxes[k], ENC)); ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(s)
        ax[i, 0].text(-10, ENC / 2, k.split(" ")[0], ha="right", va="center", fontsize=12)
    fig.suptitle(f"Encoder input (140x140) at TRANSIT step {step}")
    fig.tight_layout(); fig.savefig(a.out / "fig3_encoder_inputs.png", dpi=90); plt.close(fig)

    # fig4: DINOv2 distance curves
    scn = [s for s in data if s != "nominal"]
    fig, ax = plt.subplots(len(crops), 1, figsize=(10, 2.6 * len(crops)), sharex=True)
    cmap = plt.get_cmap("tab10")
    for i, k in enumerate(crops):
        for d in curves[k]["nominal"]:
            ax[i].plot(d, color="k", lw=1.5)
        for j, s in enumerate(scn):
            for n, d in enumerate(curves[k][s]):
                ax[i].plot(d, color=cmap(j), lw=0.9, label=s if n == 0 else None)
        ax[i].set_yscale("symlog", linthresh=1e-4); ax[i].set_title(k); ax[i].set_ylabel("1 - cos to nominal")
    ax[0].legend(ncol=4, fontsize=8); ax[-1].set_xlabel("TRANSIT step (black = nominal, leave-one-out)")
    fig.tight_layout(); fig.savefig(a.out / "fig4_dino_distance.png", dpi=90); plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
