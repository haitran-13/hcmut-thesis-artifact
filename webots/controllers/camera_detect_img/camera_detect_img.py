#!/usr/bin/env python3
"""Conveyor-side (45-degree) camera controller with online RSSM + ANFIS anomaly detection.

After each episode is collected, scores it with the trained RSSM + ANFIS
detector and logs the result.

Detection output per episode:
  stdout  : [Detect] ep=XXXX score=0.8234 -> ANOMALY
  file    : /tmp/cam45_detection_log.csv  (ep, score, label, appended each episode)

Required env vars (optional — detection disabled if not set):
  CAM45_DETECTOR_ANFIS  path to anfis_detector.pt  (default: auto-detect from repo)
  CAM45_SCORE_THRESHOLD float threshold (default: 0.5)

Usage (Webots world file):
  Set the camera robot's controller to "camera_detect_c4".
"""

from __future__ import annotations

import os
import sys
import time
import collections

_CTRL_DIR = os.path.dirname(os.path.abspath(__file__))
_CTRLS_DIR = os.path.dirname(_CTRL_DIR)
_WEBOTS_DIR = os.path.dirname(_CTRLS_DIR)
_CODE_DIR = os.path.dirname(_WEBOTS_DIR)
_REPO_DIR = os.path.dirname(_CODE_DIR)
_VENV_SITE = os.path.join(_REPO_DIR, ".venv", "lib", "python3.10", "site-packages")
_RSSM_DIR = os.path.join(_CODE_DIR, "rssm")
for _path in (_CODE_DIR, _RSSM_DIR, _VENV_SITE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from controller import Robot

from utils.camera45_geometry import clamp_crop_box, crop_resize_rgb, normalize_chw
from components import RSSMModel
from phase2_2_pipeline import kl_divergence

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_ENCODER_SIZE = int(os.environ.get("CAM45_ENCODER_SIZE", "140"))
_DINOV2_ONNX = os.environ.get(
    "CAM45_DINOV2_ONNX",
    os.path.join(_CODE_DIR, "models", "encoder", f"dinov2_small_fixed_cls{_ENCODER_SIZE}.onnx"),
)
_ANFIS_CHECKPOINT = os.environ.get(
    "CAM45_DETECTOR_ANFIS",
    os.path.join(_CODE_DIR, "models", "anfis", "anfis_detector.pt"),
)
# TRANSIT-end model: trained on episode-aggregated features [kl_mean, kl_std, kl_max, x3_mean, x3_std].
# v2 uses 5 transit-aggregated features with scaler — validated in Session 16 (RSR=68.42%).
_ANFIS_TRANSIT_SCORE_CHECKPOINT = os.environ.get(
    "CAM45_TRANSIT_SCORE_ANFIS",
    os.path.join(_CODE_DIR, "models", "anfis", "anfis_transit_v2.pt"),
)
# Real-time alpha model: per-step ANFIS on [kl_latest, x3_std], no scaler (v4).
_ANFIS_REALTIME_CHECKPOINT = os.environ.get(
    "CAM45_REALTIME_ALPHA_ANFIS",
    os.path.join(_CODE_DIR, "models", "anfis", "anfis_transit_v4.pt"),
)
_RSSM_CHECKPOINT = os.environ.get(
    "CAM45_RSSM_CHECKPOINT",
    os.path.join(_CODE_DIR, "models", "rssm", "rssm_phase2_2_camera45.pt"),
)
_SCORE_THRESHOLD = float(os.environ.get("CAM45_SCORE_THRESHOLD", "0.5"))

_SIGNAL_FILE = "/tmp/rssm_x1_e2e.txt"
_PHASE_FILE = "/tmp/eval_phase.txt"
_EPISODE_FILE = "/tmp/cam45_episode.txt"
_JOINTS_FILE = "/tmp/cam45_joints.txt"
_DETECTION_LOG = "/tmp/cam45_detection_log.csv"
_RISK_FILE = "/tmp/cam45_risk_alpha.txt"

# Per-step KL → alpha thresholds (tunable via env vars)
_KL_WINDOW = int(os.environ.get("CAM45_KL_WINDOW", "20"))
_KL_MEDIUM = float(os.environ.get("CAM45_KL_MEDIUM", "0.45"))
_KL_HIGH = float(os.environ.get("CAM45_KL_HIGH", "0.75"))
_KL_CRITICAL = float(os.environ.get("CAM45_KL_CRITICAL", "1.30"))

# Multi-step prediction (Layer 1)
_N_PREDICT = int(os.environ.get("CAM45_N_PREDICT", "20"))
_PRED_ERROR_HIGH = float(os.environ.get("CAM45_PRED_ERROR_HIGH", "7.0"))
_PRED_ERROR_CRITICAL = float(os.environ.get("CAM45_PRED_ERROR_CRITICAL", "12.0"))
_PRED_MIN_TRANSIT_STEP = int(os.environ.get("CAM45_PRED_MIN_TRANSIT", "30"))
_TRANSIT_POSE = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]

# TRANSIT-end ANFIS alert (Layer 2)
_TRANSIT_ALERT_FILE = "/tmp/cam45_transit_alert.txt"

_PHASE_TRAIN_DIR = os.environ.get(
    "CAM45_DATASET_DIR",
    os.path.join(_CODE_DIR, "results", "datasets", "phase_train"),
)

_PICK_CENTER_X = 112
_PICK_CENTER_Y = 555
_PICK_CROP_SIZE = 224
_EMB_DELTA_MAX = 0.35
_X3_MAX = 0.08
_X3_STD_WINDOW = int(os.environ.get("CAM45_X3_STD_WINDOW", "10"))
_ALPHA_CONF_KL_BYPASS = float(os.environ.get("CAM45_ALPHA_CONF_KL_BYPASS", "0.65"))
_ALPHA_CONF_RAMP_STEPS = float(os.environ.get("CAM45_ALPHA_CONF_RAMP_STEPS", "100"))
_ALPHA_X3_SPIKE_HARD = float(os.environ.get("CAM45_ALPHA_X3_SPIKE_HARD", "0.15"))

# x3 buffer: accumulate all x3_raw values during TRANSIT for v2 feature extraction
_TRANSIT_X3_BUF_MIN = 2

# ---------------------------------------------------------------------------
# ANFIS model (Sugeno-type)
# ---------------------------------------------------------------------------

class ANFIS(nn.Module):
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

# ---------------------------------------------------------------------------
# Load detector
# ---------------------------------------------------------------------------

def _load_detector(anfis_path: str, rssm_path: str):
    ck_anfis = torch.load(anfis_path, map_location="cpu")
    cfg = ck_anfis["anfis_config"]
    anfis = ANFIS(n_features=cfg["n_features"], n_rules=cfg["n_rules"])
    anfis.load_state_dict(ck_anfis["anfis_state_dict"])
    anfis.eval()
    scaler_mean = np.array(ck_anfis["scaler_mean"], dtype=np.float32)
    scaler_std = np.array(ck_anfis["scaler_std"], dtype=np.float32)

    ck_rssm = torch.load(rssm_path, map_location="cpu")
    rssm = RSSMModel(action_dim=ck_rssm.get("config", {}).get("action_dim", 6))
    rssm.load_state_dict(ck_rssm["model_state_dict"])
    rssm.eval()

    return rssm, anfis, scaler_mean, scaler_std


def _load_anfis(anfis_path: str):
    ck = torch.load(anfis_path, map_location="cpu")
    cfg = ck["anfis_config"]
    anfis = ANFIS(n_features=cfg["n_features"], n_rules=cfg["n_rules"])
    anfis.load_state_dict(ck["anfis_state_dict"])
    anfis.eval()
    return anfis, ck


# ---------------------------------------------------------------------------
# Feature extraction (inline — no import from fusion_eval)
# ---------------------------------------------------------------------------

def _score_episode_kl(rssm: RSSMModel, emb: np.ndarray, joints: np.ndarray) -> float:
    seq = torch.from_numpy(emb.astype(np.float32))
    jnt = torch.from_numpy(joints.astype(np.float32))
    state = rssm.dynamics.init_state(batch_size=1, device=torch.device("cpu"))
    kls = []
    with torch.no_grad():
        for t in range(1, seq.shape[0]):
            out = rssm.forward_step(state, jnt[t - 1: t], seq[t: t + 1])
            state = out["post_state"]
            kl = kl_divergence(
                out["post_stats"]["mean"], out["post_stats"]["std"],
                out["prior_stats"]["mean"], out["prior_stats"]["std"],
            ).item()
            kls.append(kl)
    return float(np.mean(kls)) if kls else 0.0


def _extract_features(rssm: RSSMModel, emb: np.ndarray, joints: np.ndarray, phases: list[str]) -> np.ndarray:
    mean_kl = _score_episode_kl(rssm, emb, joints)
    transit_idx = [i for i, p in enumerate(phases) if p == "TRANSIT"]
    diffs = []
    for i in range(1, len(transit_idx)):
        t_cur, t_prev = transit_idx[i], transit_idx[i - 1]
        if t_cur == t_prev + 1:
            diffs.append(np.linalg.norm(emb[t_cur] - emb[t_prev]))
    if diffs:
        d = np.array(diffs)
        x3_mean, x3_std, x3_min, x3_max = d.mean(), d.std(), d.min(), d.max()
    else:
        x3_mean = x3_std = x3_min = x3_max = 0.0
    return np.array([mean_kl, x3_mean, x3_std, x3_min, x3_max], dtype=np.float32)


def _kl_to_alpha(mean_kl: float) -> float:
    if mean_kl < _KL_MEDIUM:
        return 0.0
    elif mean_kl < _KL_HIGH:
        return 0.4
    elif mean_kl < _KL_CRITICAL:
        return 0.7
    return 1.0


def _detect(rssm, anfis, scaler_mean, scaler_std, emb, joints, phases) -> tuple[float, str]:
    feats = _extract_features(rssm, emb, joints, phases)
    feats_scaled = (feats - scaler_mean) / (scaler_std + 1e-8)
    x = torch.from_numpy(feats_scaled).unsqueeze(0)
    with torch.no_grad():
        score = float(torch.sigmoid(anfis(x)).item())
    label = "ANOMALY" if score >= _SCORE_THRESHOLD else "NORMAL"
    return score, label


def _eval_anfis_realtime(anfis: ANFIS, feats: np.ndarray) -> float:
    x = torch.from_numpy(feats.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(anfis(x)).item())

# ---------------------------------------------------------------------------
# IPC helpers
# ---------------------------------------------------------------------------

def _transit_end_anfis_fast(
    anfis: ANFIS,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    transit_kl_buf: list[float],
    transit_x3_buf: list[float],
) -> None:
    """Evaluate v2 ANFIS at TRANSIT end using aggregated [kl_mean, kl_std, kl_max, x3_mean, x3_std].

    v2 uses episode-aggregated TRANSIT statistics with a fitted scaler.
    """
    try:
        kl = np.array(transit_kl_buf, dtype=np.float32) if transit_kl_buf else np.zeros(1, dtype=np.float32)
        x3 = np.array(transit_x3_buf, dtype=np.float32) if transit_x3_buf else np.zeros(1, dtype=np.float32)
        feats = np.array([
            kl.mean(), kl.std(), kl.max(),
            x3.mean(), x3.std(),
        ], dtype=np.float32)
        feats_scaled = (feats - scaler_mean) / (scaler_std + 1e-8)
        x = torch.from_numpy(feats_scaled).unsqueeze(0)
        with torch.no_grad():
            score = float(torch.sigmoid(anfis(x)).item())
        label = "ANOMALY" if score >= _SCORE_THRESHOLD else "NORMAL"
        print(
            f"[TRANSIT-end ANFIS] score={score:.4f} -> {label}"
            f" [kl_mean={kl.mean():.4f} kl_max={kl.max():.4f}"
            f" x3_mean={x3.mean():.4f} x3_std={x3.std():.4f}]",
            flush=True,
        )
        with open(_TRANSIT_ALERT_FILE, "w") as _f:
            _f.write(f"{score:.6f}\n")
    except Exception as exc:
        print(f"[TRANSIT-end ANFIS] error: {exc}", flush=True)
        with open(_TRANSIT_ALERT_FILE, "w") as _f:
            _f.write("0.0\n")


def _bgra_to_rgb(raw_bytes: bytes, width: int, height: int) -> np.ndarray:
    bgra = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)


def _max_box_diff(prev_gray: np.ndarray, cur_gray: np.ndarray, box_size: int = 7) -> float:
    diff = np.abs(cur_gray.astype(np.float32) - prev_gray.astype(np.float32)) / 255.0
    if diff.shape[0] < box_size or diff.shape[1] < box_size:
        return float(diff.max())
    padded = np.pad(diff, ((1, 0), (1, 0)), mode="constant")
    integral = padded.cumsum(axis=0).cumsum(axis=1)
    box = (
        integral[box_size:, box_size:] - integral[:-box_size, box_size:]
        - integral[box_size:, :-box_size] + integral[:-box_size, :-box_size]
    ) / float(box_size * box_size)
    return float(box.max())


def _read_episode() -> int:
    try:
        with open(_EPISODE_FILE) as f:
            return int(f.read().strip())
    except Exception:
        return -1


def _read_phase() -> str:
    try:
        with open(_PHASE_FILE) as f:
            return f.read().strip()
    except Exception:
        return "UNKNOWN"


def _read_joints() -> list[float]:
    try:
        with open(_JOINTS_FILE) as f:
            return [float(v) for v in f.read().strip().split(",")]
    except Exception:
        return [0.0] * 6


def _flush_episode(episode_id, embeddings, joints, phases, rssm, anfis, scaler_mean, scaler_std):
    if episode_id < 0 or not embeddings:
        return
    if episode_id == 0:
        # ep0 always has WAIT_CAN (~189 frames) due to conveyor startup, making its features
        # structurally anomalous (high mean_kl, high x3_transit) regardless of fault scenario.
        # Skip detection; data is still saved for inspection.
        os.makedirs(_PHASE_TRAIN_DIR, exist_ok=True)
        emb = np.stack(embeddings).astype(np.float32)
        jnt = np.array(joints, dtype=np.float32)
        np.save(os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_emb.npy"), emb)
        np.save(os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_joints.npy"), jnt)
        np.save(os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_alpha.npy"), np.array(_episode_alphas, dtype=np.float32))
        np.save(os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_x3.npy"), np.array(_episode_x3, dtype=np.float32))
        with open(os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_phases.txt"), "w") as f:
            f.write("\n".join(phases) + "\n")
        print(f"[Cam45] saved ep={episode_id} frames={emb.shape[0]} (skipping detection: conveyor-init ep)", flush=True)
        return
    os.makedirs(_PHASE_TRAIN_DIR, exist_ok=True)
    emb = np.stack(embeddings).astype(np.float32)
    jnt = np.array(joints, dtype=np.float32)

    emb_path = os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_emb.npy")
    jnt_path = os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_joints.npy")
    phase_path = os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_phases.txt")
    alpha_path = os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_alpha.npy")
    np.save(emb_path, emb)
    np.save(jnt_path, jnt)
    np.save(alpha_path, np.array(_episode_alphas, dtype=np.float32))
    np.save(os.path.join(_PHASE_TRAIN_DIR, f"ep{episode_id:04d}_x3.npy"), np.array(_episode_x3, dtype=np.float32))  # C4 rerun: x3_raw per frame (spike-rule check)
    with open(phase_path, "w") as f:
        f.write("\n".join(phases) + "\n")
    print(f"[Cam45] saved ep={episode_id} frames={emb.shape[0]}", flush=True)

    # Online detection
    score, label = _detect(rssm, anfis, scaler_mean, scaler_std, emb, jnt, phases)
    print(f"[Detect] ep={episode_id:04d}  score={score:.4f}  -> {label}", flush=True)
    with open(_DETECTION_LOG, "a") as f:
        f.write(f"{episode_id},{score:.4f},{label}\n")


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

print("[Cam45-Detect] Loading DINOv2 ONNX ...", flush=True)
_providers = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
_ort_session = ort.InferenceSession(_DINOV2_ONNX, providers=_providers)
_input_name = _ort_session.get_inputs()[0].name
print(f"[Cam45-Detect] DINOv2 ready size={_ENCODER_SIZE} providers={_ort_session.get_providers()}", flush=True)

print(f"[Cam45-Detect] Loading RSSM + ANFIS detector from {_ANFIS_CHECKPOINT} ...", flush=True)
_rssm, _anfis, _scaler_mean, _scaler_std = _load_detector(_ANFIS_CHECKPOINT, _RSSM_CHECKPOINT)
print(f"[Cam45-Detect] Detector loaded. Threshold={_SCORE_THRESHOLD}", flush=True)

# Load TRANSIT-end score model (v2) for Layer 2 reporting — 5 aggregated features with scaler
print(f"[Cam45-Detect] Loading TRANSIT score ANFIS (v2) from {_ANFIS_TRANSIT_SCORE_CHECKPOINT} ...", flush=True)
try:
    _anfis_transit_score, _ck_transit = _load_anfis(_ANFIS_TRANSIT_SCORE_CHECKPOINT)
    _cfg_t = _ck_transit["anfis_config"]
    _transit_scaler_mean = np.array(_ck_transit["scaler_mean"], dtype=np.float32)
    _transit_scaler_std = np.array(_ck_transit["scaler_std"], dtype=np.float32)
    print(
        f"[Cam45-Detect] Transit score ANFIS v2 loaded (n_features={_cfg_t['n_features']}"
        f" n_rules={_cfg_t['n_rules']} features={_ck_transit.get('feature_names', '?')})",
        flush=True,
    )
except Exception as _e:
    print(f"[Cam45-Detect] Transit score ANFIS v2 not found ({_e}), using main detector", flush=True)
    _anfis_transit_score = _anfis
    _transit_scaler_mean = _scaler_mean
    _transit_scaler_std = _scaler_std

# Load real-time alpha model (v4): per-step [kl_latest, x3_std]
print(f"[Cam45-Detect] Loading real-time alpha ANFIS (v4) from {_ANFIS_REALTIME_CHECKPOINT} ...", flush=True)
_anfis_rt = None
try:
    _anfis_rt, _ck_rt = _load_anfis(_ANFIS_REALTIME_CHECKPOINT)
    _cfg_rt = _ck_rt["anfis_config"]
    print(
        f"[Cam45-Detect] Real-time alpha ANFIS loaded (n_features={_cfg_rt['n_features']}"
        f" n_rules={_cfg_rt['n_rules']} features={_ck_rt.get('feature_names', '?')})",
        flush=True,
    )
except Exception as _e:
    print(f"[Cam45-Detect] Real-time alpha ANFIS unavailable ({_e}), falling back to KL heuristic", flush=True)

# Clear detection log for this run
with open(_DETECTION_LOG, "w") as _f:
    _f.write("episode,score,label\n")

robot = Robot()
timestep = int(robot.getBasicTimeStep())
camera = robot.getDevice("45deg_camera")
camera.enable(timestep)
cam_w, cam_h = camera.getWidth(), camera.getHeight()
_crop_box = clamp_crop_box(_PICK_CENTER_X, _PICK_CENTER_Y, _PICK_CROP_SIZE, cam_w, cam_h)
# C4 rerun: CAM45_CROP_BOX="x0,y0,x1,y1" replaces the crop the encoder sees (C4 = 109,80,549,520). Unset = paper crop.
if os.environ.get("CAM45_CROP_BOX"):
    _crop_box = tuple(int(v) for v in os.environ["CAM45_CROP_BOX"].split(","))
print(f"[Cam45-Detect] crop box={_crop_box}", flush=True)
print(f"[Cam45-Detect] Camera enabled res={cam_w}x{cam_h}", flush=True)
print(f"[Cam45-Detect] Dataset output dir: {_PHASE_TRAIN_DIR}", flush=True)

_baseline_emb = None
_prev_crop_gray = None
_step = 0
_t0 = time.time()
_current_episode = -1
_episode_embeds: list[np.ndarray] = []
_episode_joints: list[list[float]] = []
_episode_phases: list[str] = []
_episode_alphas: list[float] = []
_episode_x3: list[float] = []

with open(_SIGNAL_FILE, "w") as _f:
    _f.write("0.0,0.0\n")
with open(_RISK_FILE, "w") as _f:
    _f.write("0.0\n")

# Real-time RSSM state (per-step, for recovery alpha signal)
_rssm_state_rt = _rssm.dynamics.init_state(batch_size=1, device=torch.device("cpu"))
_rt_prev_joints: list[float] | None = None
_rt_x3_latest = 0.0

# Layer 1: multi-step prediction state
_pred_buffer: dict[int, np.ndarray] = {}   # {transit_local_step: predicted_emb}
_transit_step_local: int = 0               # steps elapsed in current TRANSIT phase
_episode_kl: list[float] = []             # per-step KL for full episode (Layer 2 input)
_prev_phase: str = ""
_x3_deque = collections.deque(maxlen=max(2, _X3_STD_WINDOW))

# Buffers for v2 TRANSIT feature extraction (accumulate all TRANSIT-phase values)
_transit_kl_buf: list[float] = []   # KL divergence values during TRANSIT
_transit_x3_buf: list[float] = []   # x3_raw pixel-diff values during TRANSIT
print("[Cam45-Detect] Transit ANFIS v2: accumulating kl+x3 buffers during TRANSIT phase", flush=True)

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

_IMG_DIR = os.environ.get("CAM45_IMG_DIR", "")
_IMG_EPS = os.environ.get("CAM45_IMG_EPS", "")
_IMG_STRIDE = max(1, int(os.environ.get("CAM45_IMG_STRIDE", "1")))
_IMG_CROP = os.environ.get("CAM45_IMG_CROP", "0") == "1"
if _IMG_DIR:
    os.makedirs(_IMG_DIR, exist_ok=True)

while robot.step(timestep) != -1:
    # --- Latency Measurement ---
    _loop_start = time.perf_counter()

    raw = camera.getImage()
    if raw is None:
        continue

    rgb = _bgra_to_rgb(raw, cam_w, cam_h)
    crop = crop_resize_rgb(rgb, _crop_box, _ENCODER_SIZE)

    inp = normalize_chw(crop)
    emb = _ort_session.run(None, {_input_name: inp})[0].astype(np.float32).reshape(-1)
    emb_norm = emb / max(float(np.linalg.norm(emb)), 1e-6)

    # Compute x3_raw: full-frame pixel diff (no ROI mask).
    # Smooth motion → constant x3_raw → low x3_std.
    # Jerky/vibration → fluctuating x3_raw → high x3_std.
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if _prev_crop_gray is None:
        x3_raw = 0.0
    else:
        x3_raw = _max_box_diff(_prev_crop_gray, crop_gray)
    x3_motion = float(np.clip(x3_raw / _X3_MAX, 0.0, 1.0))
    _prev_crop_gray = crop_gray

    episode_id = _read_episode()
    phase_name = _read_phase()

    if episode_id != _current_episode:
        _flush_episode(
            _current_episode, _episode_embeds, _episode_joints, _episode_phases,
            _rssm, _anfis, _scaler_mean, _scaler_std,
        )
        _episode_embeds = []
        _episode_joints = []
        _episode_phases = []
        _episode_alphas = []
        _episode_x3 = []
        _current_episode = episode_id
        # Reset real-time RSSM state for new episode
        _rssm_state_rt = _rssm.dynamics.init_state(batch_size=1, device=torch.device("cpu"))
        _rt_prev_joints = None
        _rt_x3_latest = 0.0
        _pred_buffer = {}
        _transit_step_local = 0
        _episode_kl = []
        _transit_kl_buf = []
        _transit_x3_buf = []
        _x3_deque.clear()
        with open(_TRANSIT_ALERT_FILE, "w") as _f:
            _f.write("0.0\n")

    cur_joints = _read_joints()
    if _current_episode >= 0:
        _episode_embeds.append(emb.copy())
        _episode_joints.append(cur_joints)
        _episode_phases.append(phase_name if phase_name else "UNKNOWN")
        # Image copy of camera_detect_c4 (only addition): frame 0 of every episode as full RGB; every
        # CAM45_IMG_STRIDE-th frame of CAM45_IMG_EPS ("all" or "46,47") as full RGB, or as the encoder crop if CAM45_IMG_CROP=1.
        if _IMG_DIR:
            _k = len(_episode_embeds) - 1
            _sel = _IMG_EPS == "all" or str(_current_episode) in _IMG_EPS.split(",")
            if _k == 0 or (_sel and _k % _IMG_STRIDE == 0):
                _img = crop if (_IMG_CROP and _k > 0) else rgb
                cv2.imwrite(os.path.join(_IMG_DIR, f"ep{_current_episode:04d}_f{_k:04d}.png"), cv2.cvtColor(_img, cv2.COLOR_RGB2BGR))

    # Layer 2: TRANSIT-end detection — fire when phase leaves TRANSIT
    if _prev_phase == "TRANSIT" and phase_name != "TRANSIT" and _current_episode > 0:
        _transit_end_anfis_fast(
            _anfis_transit_score, _transit_scaler_mean, _transit_scaler_std,
            _transit_kl_buf, _transit_x3_buf,
        )
        _pred_buffer = {}
        _transit_step_local = 0
        _transit_kl_buf = []
        _transit_x3_buf = []
        _x3_deque.clear()
    _prev_phase = phase_name

    # Per-step RSSM → risk alpha (all phases; KL window only active during TRANSIT)
    _rt_alpha = 0.0
    _rt_kl_latest = 0.0
    if _current_episode >= 0 and _rt_prev_joints is not None:
        _act = torch.tensor(_rt_prev_joints, dtype=torch.float32).unsqueeze(0)
        _obs = torch.from_numpy(emb.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            _out = _rssm.forward_step(_rssm_state_rt, _act, _obs)
        _rssm_state_rt = _out["post_state"]
        _rt_kl_latest = kl_divergence(
            _out["post_stats"]["mean"], _out["post_stats"]["std"],
            _out["prior_stats"]["mean"], _out["prior_stats"]["std"],
        ).item()
        _episode_kl.append(_rt_kl_latest)

        if phase_name == "TRANSIT":
            # Accumulate TRANSIT buffers for v2 feature extraction at TRANSIT-end.
            _transit_kl_buf.append(_rt_kl_latest)
            _transit_x3_buf.append(x3_raw)
            _transit_step_local += 1

            # Per-step real-time alpha: ANFIS v4 on [kl_latest, x3_std] + temporal confidence ramp.
            if _anfis_rt is not None:
                _x3_deque.append(x3_raw)
                x3_std = float(np.std(list(_x3_deque))) if len(_x3_deque) >= 2 else 0.0
                _rt_x3_latest = x3_std
                _rt_feats = np.array([_rt_kl_latest, x3_std], dtype=np.float32)
                _raw_alpha = _eval_anfis_realtime(_anfis_rt, _rt_feats)
                _confidence = 1.0
                if _rt_kl_latest < _ALPHA_CONF_KL_BYPASS:
                    _confidence = min(1.0, _transit_step_local / _ALPHA_CONF_RAMP_STEPS)
                _rt_alpha = _raw_alpha * _confidence
                if x3_motion > _ALPHA_X3_SPIKE_HARD:
                    _rt_alpha = max(_rt_alpha, 1.0)
            else:
                _rt_alpha = _kl_to_alpha(_rt_kl_latest)

            # --- Layer 1: multi-step prediction error (active after warm-up) ---
            if _transit_step_local >= _PRED_MIN_TRANSIT_STEP:
                with torch.no_grad():
                    # Deterministic N-step rollout using TRANSIT_POSE as planned action
                    _r_deter = _rssm_state_rt.deter
                    _r_stoch = _rssm_state_rt.stoch
                    _plan_act = torch.tensor(
                        _TRANSIT_POSE, dtype=torch.float32
                    ).unsqueeze(0)
                    for _ in range(_N_PREDICT):
                        _r_deter = _rssm.dynamics.rnn(
                            torch.cat([_r_stoch, _plan_act], dim=-1), _r_deter
                        )
                        _r_params = _rssm.dynamics.prior_head(_r_deter)
                        _r_stoch = _r_params[:, : _r_params.shape[-1] // 2]  # prior mean
                    # Decode predicted embedding N steps from now
                    _pred_state = type("S", (), {"deter": _r_deter, "stoch": _r_stoch})()
                    _pred_emb_future = _rssm.decoder(_pred_state).squeeze(0).numpy()
                _pred_buffer[_transit_step_local + _N_PREDICT] = _pred_emb_future

                # Check prediction made N steps ago
                _multistep_alpha = 0.0
                if _transit_step_local in _pred_buffer:
                    _stored_pred = _pred_buffer.pop(_transit_step_local)
                    _pred_err = float(np.linalg.norm(emb - _stored_pred))
                    if _pred_err >= _PRED_ERROR_CRITICAL:
                        _multistep_alpha = 1.0
                    elif _pred_err >= _PRED_ERROR_HIGH:
                        _multistep_alpha = 0.7

                _rt_alpha = max(_rt_alpha, _multistep_alpha)
        else:
            _rt_x3_latest = 0.0
            _transit_step_local = 0
            _x3_deque.clear()
    _rt_prev_joints = cur_joints
    with open(_RISK_FILE, "w") as _f:
        _f.write(f"{_rt_alpha:.6f}\n")
    
    if _current_episode >= 0:
        _episode_alphas.append(_rt_alpha)
        _episode_x3.append(x3_raw)

    if _baseline_emb is None:
        _baseline_emb = emb_norm.copy()
        x1_pick = 0.0
    else:
        delta = float(np.linalg.norm(emb_norm - _baseline_emb))
        x1_pick = float(np.clip(delta / _EMB_DELTA_MAX, 0.0, 1.0))

    with open(_SIGNAL_FILE, "w") as _f:
        _f.write(f"{x1_pick:.6f},{x3_motion:.6f}\n")

    _loop_dt = (time.perf_counter() - _loop_start) * 1000.0
    
    if _step % 20 == 0:
        elapsed = time.time() - _t0
        _x3_std_log = _rt_x3_latest if phase_name == "TRANSIT" else 0.0
        print(
            f"[Cam45-Detect] step={_step:4d} x1={x1_pick:.4f} x3_raw={x3_motion:.4f}"
            f" x3_std={_x3_std_log:.4f} kl={_rt_kl_latest:.3f} alpha={_rt_alpha:.3f}"
            f" transit_step={_transit_step_local} phase={phase_name} t={elapsed:.1f}s"
            f" latency={_loop_dt:.2f}ms",
            flush=True,
        )

    _step += 1

