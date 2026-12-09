#!/usr/bin/env python3
"""Camera45 anomaly injection controller.

Proposal-weak copy of eval_ctrl_anomaly (preregistration). Added, all opt-in: fault weak,
PW_MODE = gm | oracle | sac (new policy, PW_TRAIN=1 learns in this loop), PW_RAND=1 and FAULT_SCENARIO=mix (drawn fault
parameters). With none of them set the behaviour is that of eval_ctrl_anomaly.

Identical to eval_ctrl.py for all phases except TRANSIT, where a fault is
injected based on the FAULT_SCENARIO environment variable:

  premature     — gripper opens at TRANSIT step 20 (S1)
  vibration     — sinusoidal joint perturbation A*sin(w*t) (S2)
  jerky         — advance-5 / hold-5 step pattern (S3)
  pause         — arm freezes at step 20 for 30 steps (S4)
  speed         — joint velocity reduced to 0.5 rad/s (S5)
  wrong_product — robot approaches / lowers to +12 cm X offset from real can (S6)

Usage:
  FAULT_SCENARIO=pause \\
  CAM45_NOMINAL_EPISODES=50 \\
  CAM45_DATASET_DIR=Code/results/datasets/phase_anomaly/s4_pause \\
  CAM45_JOINT_MAX_VELOCITY=15 \\
  CAM45_ENABLE_MOTION_LOG=0 \\
  webots --mode=fast --no-rendering --minimize --batch --stdout --stderr \\
    Code/webots/worlds/ur5e_tabletop_eval.wbt
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from controller import Supervisor

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

N_EPISODES = int(os.environ.get("CAM45_NOMINAL_EPISODES", "1"))
JOINT_MAX_VELOCITY = float(os.environ.get("CAM45_JOINT_MAX_VELOCITY", "10.0"))
GRIPPER_OPEN_PLACE_WAIT = int(os.environ.get("CAM45_GRIPPER_OPEN_PLACE_WAIT", "30"))
ENABLE_MOTION_LOG = os.environ.get("CAM45_ENABLE_MOTION_LOG", "1") != "0"
MOTION_LOG_EVERY_N = max(1, int(os.environ.get("CAM45_MOTION_LOG_EVERY_N", "1")))
FAULT_SCENARIO = os.environ.get("FAULT_SCENARIO", "nominal").strip().lower()

_VALID_FAULTS = {"premature", "vibration", "jerky", "pause", "speed", "wrong_product", "unexpected_obstacle", "nominal", "weak", "mix"}
if FAULT_SCENARIO not in _VALID_FAULTS:
    raise ValueError(
        f"FAULT_SCENARIO={FAULT_SCENARIO!r} is not valid. "
        f"Choose from: {sorted(_VALID_FAULTS)}"
    )

PHASE_FILE = "/tmp/eval_phase.txt"
EPISODE_FILE = "/tmp/cam45_episode.txt"
SIGNAL_FILE = "/tmp/rssm_x1_e2e.txt"
JOINTS_FILE = "/tmp/cam45_joints.txt"
RISK_FILE = "/tmp/cam45_risk_alpha.txt"
MOTION_LOG = "/tmp/cam45_anomaly_motion.jsonl"
CAN_STATUS_FILE = "/tmp/cam45_can_status.json"
PICK_COMPLETE_FILE = "/tmp/cam45_pick_complete.txt"
PLACE_COMPLETE_FILE = "/tmp/cam45_place_complete.txt"
CAN_CLAIM_FILE = "/tmp/cam45_can_claim.json"
INVALID_SUPPLY_FILE = "/tmp/cam45_invalid_supply.json"
OUTCOME_FILE = os.environ.get("CAM45_OUTCOME_FILE", "/tmp/cam45_episode_outcomes.jsonl")

_CTRL_DIR = Path(__file__).resolve().parent
_WEBOTS_DIR = _CTRL_DIR.parent.parent
_CODE_DIR = _WEBOTS_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_CODE_DIR / "sac") not in sys.path:
    sys.path.insert(0, str(_CODE_DIR / "sac"))

PW_MODE = os.environ.get("PW_MODE", "")  # "" | gm | oracle | sac
PW_TRAIN = os.environ.get("PW_TRAIN", "0") != "0"
PW_RAND = os.environ.get("PW_RAND", "0") != "0"
PW_POLICY = os.environ.get("PW_POLICY", "")
PW_OUT = os.environ.get("PW_OUT", "")
PW_SEED = int(os.environ.get("PW_SEED", "0"))
PW_QNOM = os.environ.get("PW_QNOM", str(_CODE_DIR / "q_nom.npy"))
PW_MIX = FAULT_SCENARIO == "mix"
PW_ON = bool(PW_MODE or PW_RAND or PW_MIX)
_pc = None
_pw = {"agent": None, "ep": None, "fp": None, "n_ep": 0, "log": None}
if PW_ON:
    sys.path.insert(0, str(_CTRL_DIR))
    import pw_core as _pc  # noqa: E402

    if PW_MODE not in ("", "gm", "gq", "oracle", "oracle6", "sac"):
        raise SystemExit(f"PW_MODE={PW_MODE!r}: expected gm, gq, oracle, oracle6 or sac")
    if PW_MODE and os.environ.get("CAM45_USE_RESIDUAL_SAC", "0") != "0":
        raise SystemExit("PW_MODE and CAM45_USE_RESIDUAL_SAC are exclusive")
    if PW_MIX and not (PW_MODE == "sac" and PW_TRAIN):
        raise SystemExit("FAULT_SCENARIO=mix is for PW_MODE=sac PW_TRAIN=1 only")
    if (PW_RAND or PW_MIX) and not os.environ.get("CAM45_CONVEYOR_SEED", "").strip():
        raise SystemExit("PW_RAND and mix need CAM45_CONVEYOR_SEED")
    if PW_RAND and FAULT_SCENARIO not in _pc.FAULTS:
        raise SystemExit(f"PW_RAND=1 needs one of {_pc.FAULTS}, not {FAULT_SCENARIO!r}")
    print(f"[Cam45-PW] mode={PW_MODE or 'none'} train={int(PW_TRAIN)} rand={int(PW_RAND)} mix={int(PW_MIX)}", flush=True)

USE_RESIDUAL_SAC = os.environ.get("CAM45_USE_RESIDUAL_SAC", "0") != "0"
SAC_CHECKPOINT = os.environ.get(
    "CAM45_SAC_CHECKPOINT",
    str(_CODE_DIR / "models" / "sac" / "sac_final.pt"),
)
SAC_ALPHA_MIN = float(os.environ.get("CAM45_SAC_ALPHA_MIN", "0.20"))
SAC_ACTION_SCALE = float(os.environ.get("CAM45_SAC_ACTION_SCALE", "0.30"))
SAC_DETERMINISTIC = os.environ.get("CAM45_SAC_DETERMINISTIC", "1") != "0"
SAC_ALPHA_ENTER = float(os.environ.get("CAM45_SAC_ALPHA_ENTER", f"{SAC_ALPHA_MIN:.6f}"))
SAC_ALPHA_EXIT = float(os.environ.get("CAM45_SAC_ALPHA_EXIT", "0.12"))
SAC_ENABLE_EMERGENCY_STOP = os.environ.get("CAM45_SAC_EMERGENCY_STOP", "1") != "0"
SAC_EMERGENCY_ALPHA = float(os.environ.get("CAM45_SAC_EMERGENCY_ALPHA", "0.90"))
SAC_EMERGENCY_CONSEC = max(1, int(os.environ.get("CAM45_SAC_EMERGENCY_CONSEC", "8")))

BASELINE_FAILSAFE_WHEN_NO_SAC = os.environ.get("CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC", "0") != "0"
BASELINE_FAILSAFE_ALPHA = float(os.environ.get("CAM45_BASELINE_FAILSAFE_ALPHA", "0.60"))
BASELINE_FAILSAFE_CONSEC = max(1, int(os.environ.get("CAM45_BASELINE_FAILSAFE_CONSEC", "5")))
FAILSAFE_GRACE_STEPS = max(0, int(os.environ.get("CAM45_FAILSAFE_GRACE_STEPS", "35")))
FAILSAFE_MIN_TRANSIT_STEP = max(0, int(os.environ.get("CAM45_FAILSAFE_MIN_TRANSIT_STEP", "20")))

# Paper May18 — TRANSIT condition-based + supply sync IPC
TRANSIT_MAX_STEPS = max(60, int(os.environ.get("CAM45_TRANSIT_MAX_STEPS", "300")))
TRANSIT_REACH_TOL = float(os.environ.get("CAM45_TRANSIT_REACH_TOL", "0.08"))
TRANSIT_MIN_STEPS = max(0, int(os.environ.get("CAM45_TRANSIT_MIN_STEPS", "30")))
EPISODE_DONE_FILE = "/tmp/cam45_episode_done.txt"

UR5E_BASE_WORLD = (0.0, 0.0, 0.4)
CAN_PICK_ZONE_WORLD = (0.0, 0.65, 0.085)
RACKET_PLACE_ZONE_WORLD = (0.0, -0.65, 0.085)

PICK_GRASP_HEIGHT = 0.34
PLACE_RELEASE_HEIGHT = 0.58

HOME_POSE = [math.pi / 2, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0]
TRANSIT_POSE = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]

PLACE_SLOT_OFFSETS = [
    (-0.07, -0.04),
    (0.07, -0.04),
    (-0.07, 0.04),
    (0.07, 0.04),
]

# Fault parameters
_VIBRATION_AMP = float(os.environ.get("CAM45_FAULT_VIBRATION_AMP", "0.15"))  # rad
_VIBRATION_FREQ = float(os.environ.get("CAM45_FAULT_VIBRATION_FREQ", "0.5"))  # rad/step
_JERKY_ADVANCE = max(1, int(os.environ.get("CAM45_FAULT_JERKY_ADVANCE", "5")))
_JERKY_HOLD = max(1, int(os.environ.get("CAM45_FAULT_JERKY_HOLD", "5")))
_PAUSE_START_STEP = max(0, int(os.environ.get("CAM45_FAULT_PAUSE_START", "20")))
_PAUSE_DURATION = max(1, int(os.environ.get("CAM45_FAULT_PAUSE_DURATION", "30")))
_SPEED_ANOMALY_VEL = float(os.environ.get("CAM45_FAULT_SPEED_VEL", "0.5"))  # rad/s
_WEAK_GAIN = float(os.environ.get("CAM45_FAULT_WEAK_GAIN", "0.3"))  # P x s on _WEAK_JOINTS
_WEAK_JOINTS, _P_DEFAULT = (0, 1), 10.0  # Webots RotationalMotor controlPID default (10, 0, 0)
_PREMATURE_STEP = max(0, int(os.environ.get("CAM45_FAULT_PREMATURE_STEP", "20")))
# wrong_product: robot lowers to a position offset from the real can → grabs edge or misses
_WRONG_PRODUCT_X_OFFSET = 0.12  # metres, offset in X from nominal pick zone

# unexpected_obstacle
_OBSTACLE_DEF = "UNEXPECTED_OBSTACLE"
# Original near-path obstacle config (ver1). Env-var overridable for future experiments.
_OBSTACLE_W = float(os.environ.get("CAM45_OBSTACLE_W", "0.1"))
_OBSTACLE_D = float(os.environ.get("CAM45_OBSTACLE_D", "0.1"))
_OBSTACLE_H = float(os.environ.get("CAM45_OBSTACLE_H", "0.6"))
_OBSTACLE_SPAWN_X = float(os.environ.get("CAM45_OBSTACLE_SPAWN_X", "0.25"))
_OBSTACLE_SPAWN_Y = float(os.environ.get("CAM45_OBSTACLE_SPAWN_Y", "0.0"))
_OBSTACLE_SPAWN_Z = float(os.environ.get("CAM45_OBSTACLE_SPAWN_Z", "0.3"))

DH_PARAMS = [
    (0.0, 0.1625, math.pi / 2.0),
    (-0.425, 0.0, 0.0),
    (-0.3922, 0.0, 0.0),
    (0.0, 0.1333, math.pi / 2.0),
    (0.0, 0.0997, -math.pi / 2.0),
    (0.0, 0.0996, 0.0),
]

_sac_actor = None
_sac_gate_active = False
_episode_step_counter = 0
_transit_start_step = 0
_transit_end_step = 0
_transit_dev_sum = 0.0
_transit_total_steps = 0
_transit_residual_mags: List[float] = []
_transit_timed_out = False
_transit_reached = False


def _dh_mat(a, d, alpha, theta):
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return [
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _matmul4(a, b):
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(4))
    return out


def _fk_position(q):
    q_work = list(q)
    q_work[0] += math.pi
    transform = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for idx, (a, d, alpha) in enumerate(DH_PARAMS):
        transform = _matmul4(transform, _dh_mat(a, d, alpha, q_work[idx]))
    return transform[0][3], transform[1][3], transform[2][3]


def _invert_3x3(m):
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-10:
        return None
    inv = 1.0 / det
    return [
        [(e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv],
        [(f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv],
        [(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv],
    ]


def _ik_position(target_world, seed, max_iters=150, tol=0.005, lam=0.05):
    tx = target_world[0] - UR5E_BASE_WORLD[0]
    ty = target_world[1] - UR5E_BASE_WORLD[1]
    tz = target_world[2] - UR5E_BASE_WORLD[2]
    q = list(seed)
    eps = 1e-4
    for _ in range(max_iters):
        q[3] = -math.pi / 2 - q[1] - q[2]
        q[4] = -math.pi / 2
        q[5] = 0.0
        px, py, pz = _fk_position(q)
        ex, ey, ez = tx - px, ty - py, tz - pz
        err = math.sqrt(ex * ex + ey * ey + ez * ez)
        if err < tol:
            return q, err, True
        jac = [[0.0] * 3 for _ in range(3)]
        for col in range(3):
            qp = list(q)
            qp[col] += eps
            qp[3] = -math.pi / 2 - qp[1] - qp[2]
            p2x, p2y, p2z = _fk_position(qp)
            jac[0][col] = (p2x - px) / eps
            jac[1][col] = (p2y - py) / eps
            jac[2][col] = (p2z - pz) / eps
        jjt = [[sum(jac[r][k] * jac[c][k] for k in range(3)) for c in range(3)] for r in range(3)]
        for r in range(3):
            jjt[r][r] += lam ** 2
        inv = _invert_3x3(jjt)
        if inv is None:
            break
        vec = [sum(inv[r][c] * [ex, ey, ez][c] for c in range(3)) for r in range(3)]
        for col in range(3):
            dq = sum(jac[row][col] * vec[row] for row in range(3))
            q[col] += max(-0.1, min(0.1, dq))
    q[3] = -math.pi / 2 - q[1] - q[2]
    q[4] = -math.pi / 2
    q[5] = 0.0
    px, py, pz = _fk_position(q)
    err = math.sqrt((tx - px) ** 2 + (ty - py) ** 2 + (tz - pz) ** 2)
    return q, err, err < 0.01


available = {}
for idx in range(robot.getNumberOfDevices()):
    dev = robot.getDeviceByIndex(idx)
    available[dev.getName()] = dev

JOINT_ALIASES = [
    ["UR5e_shoulder_pan_joint", "shoulder_pan_joint"],
    ["UR5e_shoulder_lift_joint", "shoulder_lift_joint"],
    ["UR5e_elbow_joint", "elbow_joint"],
    ["UR5e_wrist_1_joint", "wrist_1_joint"],
    ["UR5e_wrist_2_joint", "wrist_2_joint"],
    ["UR5e_wrist_3_joint", "wrist_3_joint"],
]

joints = []
joint_sensors = []
resolved_names = []
for aliases in JOINT_ALIASES:
    for candidate in aliases:
        dev = available.get(candidate)
        if dev is not None and hasattr(dev, "setPosition"):
            joints.append(dev)
            resolved_names.append(candidate)
            sensor = dev.getPositionSensor() if hasattr(dev, "getPositionSensor") else None
            if sensor is not None:
                sensor.enable(timestep)
                joint_sensors.append(sensor)
            break

gripper_motors = []
_all_gripper_motors = []
for idx in range(robot.getNumberOfDevices()):
    dev = robot.getDeviceByIndex(idx)
    name = dev.getName().lower()
    if (
        hasattr(dev, "setPosition")
        and "finger" in name
        and "joint" in name
        and name not in {item.lower() for item in resolved_names}
    ):
        _all_gripper_motors.append(dev)

for dev in _all_gripper_motors:
    if "joint_1" in dev.getName().lower():
        gripper_motors.append(dev)
if not gripper_motors:
    gripper_motors = list(_all_gripper_motors)

print(
    f"[Cam45-Anomaly] fault={FAULT_SCENARIO} joints={len(joints)}/6 "
    f"gripper={len(gripper_motors)} vel={JOINT_MAX_VELOCITY}",
    flush=True,
)


def _write_phase(phase: str) -> None:
    with open(PHASE_FILE, "w") as file:
        file.write(phase)


def _write_episode(episode: int) -> None:
    with open(EPISODE_FILE, "w") as file:
        file.write(str(episode))


def _read_signals() -> tuple[float, float]:
    try:
        with open(SIGNAL_FILE) as file:
            parts = file.read().strip().split(",")
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
    except Exception:
        pass
    return 0.0, 0.0


def _load_sac_actor():
    if not USE_RESIDUAL_SAC:
        print("[Cam45-Anomaly] residual SAC disabled (CAM45_USE_RESIDUAL_SAC=0)", flush=True)
        return None
    try:
        import torch
        from sac_agent import GaussianActor

        if not os.path.exists(SAC_CHECKPOINT):
            print(f"[Cam45-Anomaly] residual SAC checkpoint not found: {SAC_CHECKPOINT}", flush=True)
            return None
        actor = GaussianActor(obs_dim=16, act_dim=6, hidden=(256, 256), action_scale=SAC_ACTION_SCALE)
        ckpt = torch.load(SAC_CHECKPOINT, map_location="cpu")
        actor.load_state_dict(ckpt["actor"])
        actor.eval()
        print(
            f"[Cam45-Anomaly] residual SAC loaded: {SAC_CHECKPOINT} "
            f"(alpha_min={SAC_ALPHA_MIN:.2f}, deterministic={int(SAC_DETERMINISTIC)})",
            flush=True,
        )
        return actor
    except Exception as exc:
        print(f"[Cam45-Anomaly] residual SAC init failed: {exc}", flush=True)
        return None


def _read_risk_alpha() -> float:
    try:
        with open(RISK_FILE, encoding="utf-8") as file:
            return float(file.read().strip())
    except Exception:
        return 0.0


def _read_can_x() -> float:
    try:
        with open(CAN_STATUS_FILE, encoding="utf-8") as file:
            data = json.load(file)
        return float(data.get("x", CAN_PICK_ZONE_WORLD[0]))
    except Exception:
        return CAN_PICK_ZONE_WORLD[0]


def _build_sac_obs_transit(alpha: float) -> np.ndarray:
    q = np.array(_current_q(), dtype=np.float32)
    x1_pick, _x3_motion = _read_signals()
    can_x = _read_can_x()
    can_pos = np.array([can_x, CAN_PICK_ZONE_WORLD[1], 0.15], dtype=np.float32)
    phase_oh = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    gripper = np.array([1.0], dtype=np.float32)
    kl_proxy = float(np.clip(x1_pick, 0.0, 1.0))
    alpha_clip = float(np.clip(alpha, 0.0, 1.0))
    return np.concatenate(
        [q, gripper, can_pos, phase_oh, np.array([kl_proxy, alpha_clip], dtype=np.float32)],
        dtype=np.float32,
    )


def _apply_residual_to_target(base_target: List[float], alpha: float) -> List[float]:
    global _sac_gate_active, _transit_residual_mags
    if _sac_actor is None:
        return list(base_target)
    if not _sac_gate_active and alpha >= SAC_ALPHA_ENTER:
        _sac_gate_active = True
    elif _sac_gate_active and alpha <= SAC_ALPHA_EXIT:
        _sac_gate_active = False
    if not _sac_gate_active:
        return list(base_target)
    try:
        import torch

        obs = _build_sac_obs_transit(alpha)
        obs_t = torch.from_numpy(obs).unsqueeze(0)
        with torch.no_grad():
            if SAC_DETERMINISTIC:
                mean, _ = _sac_actor(obs_t)
                delta = (torch.tanh(mean) * SAC_ACTION_SCALE).squeeze(0).cpu().numpy()
            else:
                delta, _ = _sac_actor.sample(obs_t)
                delta = delta.squeeze(0).cpu().numpy()
        corrected = np.clip(
            np.asarray(base_target, dtype=np.float32) + float(alpha) * delta.astype(np.float32),
            -2.0 * np.pi,
            2.0 * np.pi,
        )
        _transit_residual_mags.append(float(alpha) * float(np.linalg.norm(delta)))
        return corrected.tolist()
    except Exception as exc:
        print(f"[Cam45-Anomaly] residual SAC step failed: {exc}", flush=True)
        return list(base_target)


def _pw_begin_episode(episode: int) -> None:
    """Section 5: fault (mix) and fault parameter of this episode from (conveyor seed, episode, fault)."""
    global FAULT_SCENARIO
    _pw["fp"] = None
    if not (PW_RAND or PW_MIX):
        return
    seed = int(os.environ["CAM45_CONVEYOR_SEED"])
    if PW_MIX:
        FAULT_SCENARIO = _pc.draw_fault(seed, episode)
    if FAULT_SCENARIO != "nominal":
        _pw["fp"] = _pc.draw_param(seed, episode, FAULT_SCENARIO)
        globals()[{"weak": "_WEAK_GAIN", "jerky": "_JERKY_HOLD", "pause": "_PAUSE_DURATION",
                   "vibration": "_VIBRATION_AMP"}[FAULT_SCENARIO]] = _pw["fp"]
    print(f"[Cam45-PW] rand seed={seed} episode={episode} fault={FAULT_SCENARIO} fp={_pw['fp']!r}", flush=True)


def _pw_tag() -> dict:
    import hashlib
    return {**_pc.TAG, "q_nom_sha256": hashlib.sha256(Path(PW_QNOM).read_bytes()).hexdigest()}


def _pw_agent():
    if _pw["agent"] is None:
        import random
        import torch
        from sac_agent import SACAgent

        random.seed(PW_SEED)  # replay sampling
        torch.manual_seed(PW_SEED)
        ag = SACAgent(obs_dim=_pc.OBS_DIM, act_dim=_pc.ACT_DIM, action_scale=1.0, warmup_steps=2000, update_every=1)
        torch.nn.init.zeros_(ag.actor.mean_head.weight)  # initial mean u = 0, so the policy starts as branch c
        torch.nn.init.zeros_(ag.actor.mean_head.bias)
        _pw["q_nom"] = np.load(PW_QNOM)
        _pw["tag"] = _pw_tag()
        if not PW_TRAIN:
            ck = torch.load(PW_POLICY, map_location="cpu", weights_only=False)
            if ck.get("pw") != _pw["tag"]:
                raise SystemExit(f"policy {PW_POLICY!r}: tag {ck.get('pw')} != {_pw['tag']}")
            ag.load(PW_POLICY)
            print(f"[Cam45-PW] policy ok {PW_POLICY}", flush=True)
        _pw["agent"], _pw["act_rng"] = ag, np.random.default_rng(PW_SEED)
    return _pw["agent"]


def _pw_credit(st: dict, r: float) -> None:
    if st["pending"]:
        st["pending"][2] += r
    else:
        st["carry"] += r
    st["ret"] += r


def _pw_push(st: dict, next_obs, done: float) -> None:
    ag = _pw["agent"]
    if st["pending"] and PW_TRAIN:
        st["pending"][3], st["pending"][4] = next_obs, done
        ag.push(*st["pending"])
        if ag.should_update():
            ag.update()
    st["pending"] = None


def _pw_close_step(st: dict, q1, k: int) -> None:
    """Reward of step k, known once q_{k+1} is read."""
    qm1 = st["qs"][-2] if len(st["qs"]) >= 2 else None
    _pw_credit(st, _pc.reward(q1, st["qs"][-1], qm1, k, st["act2"], _pw["q_nom"]))
    st["qs"].append(q1)


def _pw_sac_delta(q, alpha: float, k: int, on: bool) -> np.ndarray:
    """One TRANSIT step of the new policy: close step k - 1, act if the gate is open, return delta = 0.30 u."""
    ag = _pw_agent()
    if k == 0:
        _pw["ep"] = st = {"qs": [q], "hist": [q - _pc.Q_STAR] * 4, "prev": np.zeros(_pc.ACT_DIM), "pending": None,
                          "carry": 0.0, "ret": 0.0, "act2": 0.0, "k": 0, "alpha": 0.0, "gated": 0}
    else:
        st = _pw["ep"]
        _pw_close_step(st, q, k - 1)
        st["hist"] = [q - _pc.Q_STAR] + st["hist"][:3]
    st["k"], st["alpha"] = k, float(alpha)
    if not on or k >= _pc.W:
        st["prev"], st["act2"] = np.zeros(_pc.ACT_DIM), 0.0
        return np.zeros(_pc.ACT_DIM)
    ob = _pc.obs(q, st["hist"], st["prev"], k, alpha, _pw["q_nom"])
    _pw_push(st, ob, 0.0)
    if not PW_TRAIN:
        u = ag.select_action(ob, deterministic=True)
    elif ag._total_steps >= ag.warmup_steps:
        u = ag.select_action(ob)
    else:
        u = _pw["act_rng"].uniform(-0.3, 0.3, _pc.ACT_DIM)
    u = np.clip(np.asarray(u, float), -1.0, 1.0)
    delta = _pc.DELTA_MAX * u
    st["act2"] = float(np.sum((float(alpha) * delta) ** 2))
    st["pending"] = [ob, u.astype(np.float32), st["carry"], None, 0.0]
    st["carry"], st["prev"], st["gated"] = 0.0, u, st["gated"] + 1
    return delta


def _pw_target(base_target: List[float], alpha: float, k: int) -> List[float]:
    """a = a_base + alpha * delta while the gate is open; delta from Gm, the oracle or the new policy."""
    global _sac_gate_active
    base, q = np.asarray(base_target, float), np.asarray(_current_q(), float)
    _sac_gate_active = _pc.gate(_sac_gate_active, alpha, SAC_ALPHA_ENTER, SAC_ALPHA_EXIT)
    if PW_MODE == "sac":
        delta = _pw_sac_delta(q, alpha, k, _sac_gate_active)
    elif not _sac_gate_active:
        delta = np.zeros(_pc.ACT_DIM)
    else:
        delta = _pc.gm_delta(base) if PW_MODE == "gm" else _pc.gq_delta(q) if PW_MODE == "gq" else _pc.oracle6_delta(q) if PW_MODE == "oracle6" else _pc.oracle_delta(q)
    if not _sac_gate_active:
        return list(base_target)
    _transit_residual_mags.append(float(alpha) * float(np.linalg.norm(delta)))
    return np.clip(base + float(alpha) * delta, -2.0 * np.pi, 2.0 * np.pi).tolist()


def _pw_end(episode: int) -> None:
    """TRANSIT exit: reward of the last step, tail to step 300, final push (done = 1, appendix A1), log, checkpoint."""
    st = _pw["ep"]
    if st is None:
        return
    q = np.asarray(_current_q(), float)
    _pw_close_step(st, q, st["k"])
    _pw_credit(st, -_pc.tail(q, st["k"] + 1, _pw["q_nom"]) / _pc.R_SCALE)
    st["hist"] = [q - _pc.Q_STAR] + st["hist"][:3]
    _pw_push(st, _pc.obs(q, st["hist"], st["prev"], min(st["k"] + 1, _pc.W), st["alpha"], _pw["q_nom"]), 1.0)
    _pw["ep"] = None
    if not (PW_TRAIN and PW_OUT):
        return
    import torch

    ag = _pw["agent"]
    _pw["n_ep"] += 1
    if _pw["log"] is None:
        _pw["log"] = open(Path(PW_OUT).with_suffix(".log.jsonl"), "a")
    _pw["log"].write(json.dumps({"ep": episode, "fault": FAULT_SCENARIO, "fp": _pw["fp"], "steps": len(st["qs"]) - 1,
                                 "reached": int(_transit_reached), "return": round(st["ret"], 4), "gated": st["gated"],
                                 "buffer": len(ag.replay_buffer), "sac_alpha": round(ag.alpha, 4)}) + "\n")
    _pw["log"].flush()
    tmp = PW_OUT + ".tmp"
    ag.save(tmp)
    ck = torch.load(tmp, map_location="cpu", weights_only=False)
    ck["pw"], ck["pw_run"] = _pw["tag"], {"seed": PW_SEED, "episodes_done": _pw["n_ep"]}
    torch.save(ck, tmp)
    os.replace(tmp, PW_OUT)  # atomic: a kill mid-save leaves the previous checkpoint


def _read_can_status() -> dict:
    try:
        with open(CAN_STATUS_FILE, encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def _can_ready_status(status: dict) -> bool:
    try:
        return bool(status.get("CAN_AT_ZONE")) and abs(float(status.get("x", 999.0))) <= 0.05
    except Exception:
        return False


def _write_can_claim(episode: int, can_id: str, token: int) -> None:
    payload = {"episode": int(episode), "can_id": can_id, "token": int(token)}
    with open(CAN_CLAIM_FILE, "w", encoding="utf-8") as file:
        json.dump(payload, file)


def _wait_for_can_claim(episode: int, max_steps: int = 450) -> tuple[bool, str, str]:
    _write_phase("WAIT_CAN")
    for step_idx in range(max_steps):
        status = _read_can_status()
        if _can_ready_status(status):
            can_id = str(status.get("lead", ""))
            token = int(status.get("ready_token", -1))
            reserved_ep = int(status.get("reserved_episode", -1))
            reserved_can = str(status.get("reserved_can", ""))

            if can_id and (reserved_ep != episode or reserved_can != can_id):
                try:
                    _write_can_claim(episode, can_id, token)
                except Exception:
                    pass

            if reserved_ep == episode and reserved_can == can_id and can_id:
                return True, can_id, "ready_and_reserved"

        if _step_with_log(episode, "WAIT_CAN", step_idx) == -1:
            return False, "", "sim_exit_wait_can"
    return False, "", "wait_can_timeout"


def _write_pick_complete() -> None:
    with open(PICK_COMPLETE_FILE, "w", encoding="utf-8") as file:
        file.write("PICK_COMPLETE")


def _write_place_complete() -> None:
    with open(PLACE_COMPLETE_FILE, "w", encoding="utf-8") as file:
        file.write("PLACE_COMPLETE")


def _write_invalid_supply(reason: str) -> None:
    with open(INVALID_SUPPLY_FILE, "w", encoding="utf-8") as file:
        json.dump({"reason": reason}, file)


def _write_episode_done(episode: int, reason: str) -> None:
    """Paper May18 — signal supervisor that episode finished (any outcome).
    Supervisor uses this to gate supply (recycle/teleport if no can at zone)."""
    with open(EPISODE_DONE_FILE, "w", encoding="utf-8") as file:
        json.dump({"episode": int(episode), "reason": reason}, file)


def _current_q() -> List[float]:
    if len(joint_sensors) == 6:
        return [sensor.getValue() for sensor in joint_sensors]
    return list(HOME_POSE)


def _set_joints(targets: List[float]) -> None:
    for idx, motor in enumerate(joints):
        motor.setPosition(targets[idx])


def _set_velocity(vel: float) -> None:
    for motor in joints:
        motor.setVelocity(vel)


def _write_joints(q: List[float]) -> None:
    with open(JOINTS_FILE, "w") as file:
        file.write(",".join(f"{v:.6f}" for v in q))


def _step_with_log(episode: int, phase: str, step_idx: int) -> int:
    global _episode_step_counter
    _episode_step_counter += 1
    q = _current_q()
    _write_joints(q)
    if ENABLE_MOTION_LOG and (step_idx % MOTION_LOG_EVERY_N == 0):
        x1_pick, x3_motion = _read_signals()
        row = {
            "episode": episode,
            "step": step_idx,
            "phase": phase,
            "fault": FAULT_SCENARIO,
            "x1_pick": round(x1_pick, 6),
            "x3_motion": round(x3_motion, 6),
            "q": [round(v, 5) for v in q],
        }
        with open(MOTION_LOG, "a") as file:
            file.write(json.dumps(row) + "\n")
    return robot.step(timestep)


def _move_to(episode: int, phase: str, targets: List[float], timeout: int, tol: float = 0.08) -> bool:
    _write_phase(phase)
    _set_joints(targets)
    for step_idx in range(timeout):
        if _step_with_log(episode, phase, step_idx) == -1:
            return False
        if len(joint_sensors) == 6:
            errors = [abs(joint_sensors[i].getValue() - targets[i]) for i in range(6)]
            if all(err < tol for err in errors):
                return True
    return False


def _move_ik(episode: int, phase: str, target_world: Tuple[float, float, float], timeout: int) -> bool:
    q_sol, err, ok = _ik_position(target_world, _current_q())
    print(f"[Cam45-Anomaly] IK phase={phase} err={err:.4f} ok={ok}", flush=True)
    return _move_to(episode, phase, q_sol, timeout)


def _set_gripper(episode: int, open_gripper: bool, wait_steps: int = 20) -> None:
    phase = "GRIPPER_OPEN" if open_gripper else "GRIPPER_CLOSE"
    _write_phase(phase)
    for motor in gripper_motors:
        if hasattr(motor, "getMaxVelocity") and hasattr(motor, "setVelocity"):
            max_velocity = motor.getMaxVelocity()
            if max_velocity > 0:
                motor.setVelocity(max_velocity)
        min_pos = motor.getMinPosition()
        max_pos = motor.getMaxPosition()
        if min_pos < -1e8 or max_pos > 1e8:
            motor.setVelocity(1.0 if open_gripper else -1.0)
        else:
            span = max_pos - min_pos
            target = min_pos if open_gripper else max_pos - 0.05 * span
            motor.setPosition(target)
    for step_idx in range(wait_steps):
        if _step_with_log(episode, phase, step_idx) == -1:
            break


_WRONG_OBJ_DEF  = "WRONG_PRODUCT_ITEM"
_WRONG_OBJ_W    = 0.07
_WRONG_OBJ_D    = 0.07
_WRONG_OBJ_H    = 0.13
_HIDDEN_POS     = [0.0, 0.0, -2.0]   # below ground — no physics interaction
_PICK_ZONE_Y_TOL = 0.15


_FRONT_LANE_Y_TOL = 0.12
_FRONT_SPAWN_SPACING = 0.30
_FRONT_SPAWN_X0 = 0.60
_FRONT_SPAWN_Z = 0.15
_OUTCOME_PLACE_Y_TOL = 0.25
_OUTCOME_PLACE_Z_MIN = 0.11


def _conveyor_tail_x() -> float:
    """Return x spawn position one spacing unit after the last can on the front lane."""
    tail_x = None
    for idx in range(1, 20):
        def_name = "PRODUCT" if idx == 1 else f"PRODUCT_{idx}"
        node = robot.getFromDef(def_name)
        if node is None:
            continue
        pos = node.getField("translation").getSFVec3f()
        # only count cans actually sitting on the conveyor (z>=0.10), not fallen ones
        if abs(pos[1] - CAN_PICK_ZONE_WORLD[1]) <= _FRONT_LANE_Y_TOL and pos[2] >= 0.10:
            if tail_x is None or pos[0] > tail_x:
                tail_x = pos[0]
    return (tail_x + _FRONT_SPAWN_SPACING) if tail_x is not None else _FRONT_SPAWN_X0


def _find_can_at_pick_zone():
    """Return (node, DEF name) of can closest to pick zone centre (x=0, y=0.65)."""
    best_node = None
    best_name = ""
    best_dist = float("inf")
    for idx in range(1, 30):
        def_name = "PRODUCT" if idx == 1 else f"PRODUCT_{idx}"
        node = robot.getFromDef(def_name)
        if node is None:
            continue
        pos = node.getField("translation").getSFVec3f()
        if abs(pos[1] - CAN_PICK_ZONE_WORLD[1]) > _FRONT_LANE_Y_TOL:
            continue
        dist = abs(pos[0] - CAN_PICK_ZONE_WORLD[0])
        if dist < best_dist:
            best_dist = dist
            best_node = node
            best_name = def_name
    return best_node, best_name


def _get_can_node_by_name(can_name: str):
    if not can_name:
        return None
    return robot.getFromDef(can_name)


def _pick_confirmed(can_node, z_before: float, z_lift_min: float = 0.02) -> bool:
    if can_node is None:
        return False
    try:
        z_after = float(can_node.getField("translation").getSFVec3f()[2])
        return (z_after - float(z_before)) >= z_lift_min
    except Exception:
        return False


def _append_episode_outcome(episode: int, can_name: str, can_node, note: str = "") -> None:
    global _episode_step_counter, _transit_start_step, _transit_end_step
    global _transit_dev_sum, _transit_total_steps, _transit_residual_mags
    placed = False
    pos = [999.0, 999.0, 999.0]
    if can_node is not None:
        try:
            pos = list(can_node.getField("translation").getSFVec3f())
            placed = (
                abs(float(pos[1]) - RACKET_PLACE_ZONE_WORLD[1]) <= _OUTCOME_PLACE_Y_TOL
                and float(pos[2]) >= _OUTCOME_PLACE_Z_MIN
            )
        except Exception:
            pass
    payload = {
        "episode": int(episode),
        "fault": FAULT_SCENARIO,
        "residual_sac": int(USE_RESIDUAL_SAC),
        "can_name": can_name,
        "placed": int(placed),
        "x": float(pos[0]),
        "y": float(pos[1]),
        "z": float(pos[2]),
        "episode_steps": int(_episode_step_counter),
        "episode_time_s": round((_episode_step_counter * timestep) / 1000.0, 3),
        "transit_steps": int(_transit_end_step - _transit_start_step),
        "transit_time_s": round(((_transit_end_step - _transit_start_step) * timestep) / 1000.0, 3),
        "joint_dev_mean": round(_transit_dev_sum / _transit_total_steps, 4) if _transit_total_steps > 0 else 0.0,
        "residual_mag_mean": round(float(np.mean(_transit_residual_mags)), 4) if _transit_residual_mags else 0.0,
        "residual_mag_max": round(float(np.max(_transit_residual_mags)), 4) if _transit_residual_mags else 0.0,
        "transit_reached": int(_transit_reached),
        "transit_timed_out": int(_transit_timed_out),
        "note": note,
    }
    if PW_ON:
        payload.update(pw_mode=PW_MODE or "none", pw_fp=_pw["fp"])
    try:
        with open(OUTCOME_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception as exc:
        print(f"[Cam45-Anomaly][Outcome] write error: {exc}", flush=True)
    print(
        f"[Cam45-Anomaly][Outcome] episode={episode} fault={FAULT_SCENARIO} residual={int(USE_RESIDUAL_SAC)}"
        f" can={can_name or 'UNKNOWN'} placed={int(placed)} pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})"
        f" note={note}",
        flush=True,
    )


def _hide_can_spawn_wrong():
    can_node, _can_name = _find_can_at_pick_zone()
    can_pos: List[float] = [0.0, 0.0, 0.0]
    if can_node is not None:
        can_pos = list(can_node.getField("translation").getSFVec3f())
        can_node.getField("translation").setSFVec3f(_HIDDEN_POS)
        can_node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
        can_node.resetPhysics()
        print("[WrongProduct] can hidden", flush=True)
    else:
        print("[WrongProduct] WARNING: no can found at pick zone", flush=True)

    old = robot.getFromDef(_WRONG_OBJ_DEF)
    if old is not None:
        old.remove()

    spawn_z = CAN_PICK_ZONE_WORLD[2] + _WRONG_OBJ_H / 2 + 0.06  # extra clearance to avoid overlap
    node_str = (
        f'DEF {_WRONG_OBJ_DEF} Solid {{\n'
        f'  translation {CAN_PICK_ZONE_WORLD[0]} {CAN_PICK_ZONE_WORLD[1]} {spawn_z}\n'
        f'  children [\n'
        f'    Shape {{\n'
        f'      geometry Box {{ size {_WRONG_OBJ_W} {_WRONG_OBJ_D} {_WRONG_OBJ_H} }}\n'
        f'      appearance Appearance {{\n'
        f'        material Material {{ diffuseColor 0.85 0.15 0.10 }}\n'
        f'      }}\n'
        f'    }}\n'
        f'  ]\n'
        f'  physics Physics {{ density 400 }}\n'
        f'  boundingObject Box {{ size {_WRONG_OBJ_W} {_WRONG_OBJ_D} {_WRONG_OBJ_H} }}\n'
        f'}}\n'
    )
    robot.getRoot().getField("children").importMFNodeFromString(-1, node_str)
    print(f"[WrongProduct] red box spawned at pick zone z={spawn_z:.3f}", flush=True)
    return can_node, can_pos


def _restore_can_remove_wrong(can_node, can_pos: List[float]) -> None:
    wrong_node = robot.getFromDef(_WRONG_OBJ_DEF)
    if wrong_node is not None:
        wrong_node.remove()
        print("[WrongProduct] red box removed", flush=True)
    if can_node is not None:
        restore = [can_pos[0], CAN_PICK_ZONE_WORLD[1], 0.15]
        can_node.getField("translation").setSFVec3f(restore)
        can_node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
        can_node.resetPhysics()
        print(f"[WrongProduct] can restored to conveyor lane", flush=True)


def _park_tracked_can_to_conveyor(can_node, can_name: str) -> None:
    if can_node is None:
        return
    spawn_x = _FRONT_SPAWN_X0
    if can_name.startswith("PRODUCT_"):
        try:
            spawn_x = _FRONT_SPAWN_X0 + _FRONT_SPAWN_SPACING * (int(can_name.split("_", 1)[1]) - 1)
        except Exception:
            spawn_x = _FRONT_SPAWN_X0
    can_node.getField("translation").setSFVec3f([spawn_x, CAN_PICK_ZONE_WORLD[1], _FRONT_SPAWN_Z])
    can_node.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
    can_node.resetPhysics()
    print(f"[Recovery] parked {can_name or 'can'} -> front x={spawn_x:.2f}", flush=True)


def _spawn_obstacle() -> None:
    old = robot.getFromDef(_OBSTACLE_DEF)
    if old is not None:
        old.remove()

    node_str = (
        f'DEF {_OBSTACLE_DEF} Solid {{\n'
        f'  translation {_OBSTACLE_SPAWN_X} {_OBSTACLE_SPAWN_Y} {_OBSTACLE_SPAWN_Z}\n'
        f'  children [\n'
        f'    Shape {{\n'
        f'      geometry Box {{ size {_OBSTACLE_W} {_OBSTACLE_D} {_OBSTACLE_H} }}\n'
        f'      appearance Appearance {{\n'
        f'        material Material {{ diffuseColor 1.0 1.0 0.0 }}\n'
        f'      }}\n'
        f'    }}\n'
        f'  ]\n'
        f'  physics Physics {{ density 400 }}\n'
        f'  boundingObject Box {{ size {_OBSTACLE_W} {_OBSTACLE_D} {_OBSTACLE_H} }}\n'
        f'}}\n'
    )
    robot.getRoot().getField("children").importMFNodeFromString(-1, node_str)
    print(f"[{FAULT_SCENARIO}] yellow obstacle spawned at x={_OBSTACLE_SPAWN_X}, y={_OBSTACLE_SPAWN_Y}, z={_OBSTACLE_SPAWN_Z}", flush=True)


def _remove_obstacle() -> None:
    obs_node = robot.getFromDef(_OBSTACLE_DEF)
    if obs_node is not None:
        obs_node.remove()
        print(f"[{FAULT_SCENARIO}] obstacle removed", flush=True)


def _open_gripper_raw() -> None:
    for motor in gripper_motors:
        min_pos = motor.getMinPosition()
        max_pos = motor.getMaxPosition()
        if min_pos < -1e8 or max_pos > 1e8:
            motor.setVelocity(1.0)
        else:
            motor.setPosition(min_pos)


def _transit_with_fault(episode: int, tracked_can=None) -> Tuple[bool, bool, bool, str]:
    """Run TRANSIT phase with fault injection based on FAULT_SCENARIO.

    Returns (sim_ok, abort_episode, carried_in_transit, abort_reason):
      sim_ok        — False means simulator quit mid-step.
      abort_episode — True for premature: can is dropped, caller should skip
                      APPROACH_PLACE / LOWER_PLACE and go straight to HOME.
    """
    global _transit_dev_sum, _transit_total_steps, _transit_residual_mags
    global _transit_timed_out, _transit_reached
    _transit_dev_sum = 0.0
    _transit_total_steps = 0
    _transit_residual_mags = []
    _transit_timed_out = False
    _transit_reached = False

    _write_phase("TRANSIT")
    print(f"[Cam45-Anomaly] TRANSIT fault={FAULT_SCENARIO}", flush=True)

    if FAULT_SCENARIO == "speed":
        _set_velocity(_SPEED_ANOMALY_VEL)
        _set_joints(TRANSIT_POSE)

    elif FAULT_SCENARIO == "weak":
        for j in _WEAK_JOINTS:
            joints[j].setControlPID(_P_DEFAULT * _WEAK_GAIN, 0.0, 0.0)
        print(f"[Cam45-Anomaly] weak joints={_WEAK_JOINTS} P={_P_DEFAULT * _WEAK_GAIN}", flush=True)
        _set_joints(TRANSIT_POSE)

    elif FAULT_SCENARIO == "vibration":
        _set_joints(TRANSIT_POSE)

    else:
        _set_joints(TRANSIT_POSE)

    freeze_q: List[float] = []
    _premature_released = False
    carried_in_transit = False
    baseline_risk_consec = 0
    emergency_risk_consec = 0

    step_idx = 0
    reach_consec = 0
    while step_idx < TRANSIT_MAX_STEPS:
        base_target = list(TRANSIT_POSE)

        if FAULT_SCENARIO == "premature":
            if step_idx == _PREMATURE_STEP and not _premature_released:
                _open_gripper_raw()
                _premature_released = True
                print(f"[Cam45-Anomaly] premature release at TRANSIT step={step_idx}", flush=True)
            # Record ~40 more steps so camera captures the drop, then abort
            if _premature_released and step_idx >= _PREMATURE_STEP + 40:
                return True, True, carried_in_transit, "premature_release"

        elif FAULT_SCENARIO == "vibration":
            perturbed = list(TRANSIT_POSE)
            perturbed[1] += _VIBRATION_AMP * math.sin(_VIBRATION_FREQ * step_idx)
            perturbed[2] += _VIBRATION_AMP * 0.7 * math.sin(_VIBRATION_FREQ * step_idx + 1.0)
            base_target = perturbed

        elif FAULT_SCENARIO == "jerky":
            block = step_idx // (_JERKY_ADVANCE + _JERKY_HOLD)
            pos_in_block = step_idx % (_JERKY_ADVANCE + _JERKY_HOLD)
            if pos_in_block < _JERKY_ADVANCE:
                base_target = list(TRANSIT_POSE)
            else:
                base_target = _current_q()

        elif FAULT_SCENARIO == "pause":
            if step_idx == _PAUSE_START_STEP:
                freeze_q = _current_q()
                print(f"[Cam45-Anomaly] pause start at TRANSIT step={step_idx}", flush=True)
            if _PAUSE_START_STEP <= step_idx < _PAUSE_START_STEP + _PAUSE_DURATION:
                base_target = list(freeze_q)
            elif step_idx == _PAUSE_START_STEP + _PAUSE_DURATION:
                base_target = list(TRANSIT_POSE)
                print(f"[Cam45-Anomaly] pause end, resuming TRANSIT", flush=True)
                
        elif FAULT_SCENARIO == "unexpected_obstacle":
            if step_idx == 20:
                _spawn_obstacle()

        alpha = _read_risk_alpha()
        risk_eval_enabled = step_idx >= max(FAILSAFE_GRACE_STEPS, FAILSAFE_MIN_TRANSIT_STEP)
        if risk_eval_enabled and alpha >= BASELINE_FAILSAFE_ALPHA:
            baseline_risk_consec += 1
        else:
            baseline_risk_consec = 0
        if risk_eval_enabled and alpha >= SAC_EMERGENCY_ALPHA:
            emergency_risk_consec += 1
        else:
            emergency_risk_consec = 0

        if (
            not USE_RESIDUAL_SAC
            and BASELINE_FAILSAFE_WHEN_NO_SAC
            and baseline_risk_consec >= BASELINE_FAILSAFE_CONSEC
        ):
            print(
                "[Cam45-Anomaly] baseline failsafe triggered "
                f"step={step_idx} alpha={alpha:.3f} consec={baseline_risk_consec}",
                flush=True,
            )
            return True, True, carried_in_transit, "baseline_failsafe"

        if (
            USE_RESIDUAL_SAC
            and SAC_ENABLE_EMERGENCY_STOP
            and emergency_risk_consec >= SAC_EMERGENCY_CONSEC
        ):
            print(
                "[Cam45-Anomaly] emergency stop triggered "
                f"step={step_idx} alpha={alpha:.3f} consec={emergency_risk_consec}",
                flush=True,
            )
            return True, True, carried_in_transit, "sac_emergency_stop"

        _set_joints(_pw_target(base_target, alpha, step_idx) if PW_MODE else _apply_residual_to_target(base_target, alpha))
        if _step_with_log(episode, "TRANSIT", step_idx) == -1:
            return False, False, carried_in_transit, "sim_exit_transit"

        if len(joint_sensors) == 6:
            q_now = _current_q()
            dev = float(np.linalg.norm(np.asarray(q_now) - np.asarray(TRANSIT_POSE)))
            _transit_dev_sum += dev
            _transit_total_steps += 1

        if tracked_can is not None:
            try:
                can_pos = tracked_can.getField("translation").getSFVec3f()
                if can_pos[1] < (CAN_PICK_ZONE_WORLD[1] - 0.12) and can_pos[2] > 0.12:
                    carried_in_transit = True
            except Exception:
                pass

        # Paper May18 — condition-based: arm reached TRANSIT_POSE for 3 consec steps
        if len(joint_sensors) == 6 and step_idx > TRANSIT_MIN_STEPS:
            errors = [abs(joint_sensors[i].getValue() - TRANSIT_POSE[i]) for i in range(6)]
            if all(err < TRANSIT_REACH_TOL for err in errors):
                reach_consec += 1
                if reach_consec >= 3:
                    _transit_reached = True
                    print(
                        f"[Cam45-Anomaly] TRANSIT reached at step={step_idx} "
                        f"(consec={reach_consec})",
                        flush=True,
                    )
                    break
            else:
                reach_consec = 0

        step_idx += 1

    if not _transit_reached:
        _transit_timed_out = True
        print(
            f"[Cam45-Anomaly] TRANSIT TIMEOUT at step={step_idx}/"
            f"{TRANSIT_MAX_STEPS} fault={FAULT_SCENARIO}",
            flush=True,
        )

    if FAULT_SCENARIO == "speed":
        for motor in joints:
            max_v = motor.getMaxVelocity() if hasattr(motor, "getMaxVelocity") else JOINT_MAX_VELOCITY
            motor.setVelocity(min(JOINT_MAX_VELOCITY, max_v) if max_v > 0 else JOINT_MAX_VELOCITY)

    return True, False, carried_in_transit, ""


def _run_episode(episode: int) -> None:
    global _sac_gate_active
    global _episode_step_counter
    global _transit_start_step, _transit_end_step
    _sac_gate_active = False
    _episode_step_counter = 0
    if PW_ON:
        _pw_begin_episode(episode)
    # Paper May18 — defensive cleanup: remove any leftover obstacle from prior aborted episode
    _remove_obstacle()
    slot_idx = episode % len(PLACE_SLOT_OFFSETS)
    slot_dx, slot_dy = PLACE_SLOT_OFFSETS[slot_idx]
    place_xy = (RACKET_PLACE_ZONE_WORLD[0] + slot_dx, RACKET_PLACE_ZONE_WORLD[1] + slot_dy)

    _pick_x = CAN_PICK_ZONE_WORLD[0]
    pick_above = (_pick_x, CAN_PICK_ZONE_WORLD[1], PICK_GRASP_HEIGHT + 0.12)
    pick_down  = (_pick_x, CAN_PICK_ZONE_WORLD[1], PICK_GRASP_HEIGHT)
    place_above = (place_xy[0], place_xy[1], PLACE_RELEASE_HEIGHT + 0.12)
    place_down = (place_xy[0], place_xy[1], PLACE_RELEASE_HEIGHT)

    print(
        f"[Cam45-Anomaly] episode={episode} fault={FAULT_SCENARIO} slot={slot_idx}",
        flush=True,
    )
    _write_episode(episode)
    _set_gripper(episode, True, 15)
    _move_to(episode, "HOME", HOME_POSE, 260)
    wait_ok, _tracked_can_name, wait_note = _wait_for_can_claim(episode, max_steps=900)
    if not wait_ok:
        _write_invalid_supply(wait_note)
        _append_episode_outcome(episode, _tracked_can_name, None, note=f"INVALID_SUPPLY:{wait_note}")
        _move_to(episode, "HOME", HOME_POSE, 120)
        print(f"[Cam45-Anomaly] episode={episode} done note=invalid_supply:{wait_note}", flush=True)
        return

    _tracked_can = _get_can_node_by_name(_tracked_can_name)
    if _tracked_can is None:
        _write_invalid_supply("claimed_can_missing")
        _append_episode_outcome(episode, _tracked_can_name, None, note="INVALID_SUPPLY:claimed_can_missing")
        _move_to(episode, "HOME", HOME_POSE, 120)
        print(f"[Cam45-Anomaly] episode={episode} done note=invalid_supply:claimed_can_missing", flush=True)
        return

    # wrong_product: hide real can, spawn red box BEFORE robot approaches
    _wp_can_node, _wp_can_pos = None, [0.0, 0.0, 0.0]
    if FAULT_SCENARIO == "wrong_product":
        _wp_can_node, _wp_can_pos = _hide_can_spawn_wrong()
        for _ in range(30):   # let box settle under physics
            robot.step(timestep)

    _move_ik(episode, "APPROACH_PICK", pick_above, 180)
    _move_ik(episode, "LOWER_PICK", pick_down, 120)
    pick_z_before = 0.0
    if _tracked_can is not None:
        try:
            pick_z_before = float(_tracked_can.getField("translation").getSFVec3f()[2])
        except Exception:
            pick_z_before = 0.0
    _set_gripper(episode, False, 20)
    _move_ik(episode, "LIFT", pick_above, 140)

    if FAULT_SCENARIO != "wrong_product" and not _pick_confirmed(_tracked_can, pick_z_before):
        _write_invalid_supply("pick_not_confirmed")
        _append_episode_outcome(episode, _tracked_can_name, _tracked_can, note="INVALID_SUPPLY:pick_not_confirmed")
        _park_tracked_can_to_conveyor(_tracked_can, _tracked_can_name)
        _move_to(episode, "HOME", HOME_POSE, 160)
        print(f"[Cam45-Anomaly] episode={episode} done note=invalid_supply:pick_not_confirmed", flush=True)
        return

    _write_pick_complete()
    _transit_start_step = _episode_step_counter
    sim_ok, abort_episode, carried_in_transit, abort_reason = _transit_with_fault(episode, _tracked_can)  # <-- fault injected here
    if PW_MODE == "sac":
        _pw_end(episode)
    if FAULT_SCENARIO == "weak":  # here, not in _transit_with_fault: its aborts return early
        for j in _WEAK_JOINTS:
            joints[j].setControlPID(_P_DEFAULT, 0.0, 0.0)
    _transit_end_step = _episode_step_counter
    if not sim_ok:
        _append_episode_outcome(episode, _tracked_can_name, _tracked_can, note="sim_exit_transit")
        print(f"[Cam45-Anomaly] episode={episode} done note=sim_exit_transit", flush=True)
        return
    # Paper May18 — check abort FIRST. If aborted, classify as abort (not invalid_supply).
    # Only fire INVALID_SUPPLY if NO abort AND can wasn't carried (genuine pick/supply issue).
    if abort_episode:
        note = f"abort_after_transit:{abort_reason or 'unknown'}"
        _append_episode_outcome(episode, _tracked_can_name, _tracked_can, note=note)
        _write_place_complete()
        _move_to(episode, "HOME", HOME_POSE, 160)
        print(f"[Cam45-Anomaly] episode={episode} done note={note}", flush=True)
        return
    if FAULT_SCENARIO != "wrong_product" and not carried_in_transit:
        _write_invalid_supply("not_carried_in_transit")
        _append_episode_outcome(
            episode,
            _tracked_can_name,
            _tracked_can,
            note="INVALID_SUPPLY:not_carried_in_transit",
        )
        _park_tracked_can_to_conveyor(_tracked_can, _tracked_can_name)
        _move_to(episode, "HOME", HOME_POSE, 160)
        print(f"[Cam45-Anomaly] episode={episode} done note=invalid_supply:not_carried_in_transit", flush=True)
        return

    # premature: can just hit the floor — find it and put it back at conveyor tail.
    # do this now so the remaining ~500 steps (APPROACH_PLACE..HOME) let physics settle.
    if FAULT_SCENARIO == "premature":
        for _idx in range(1, 20):
            _def = "PRODUCT" if _idx == 1 else f"PRODUCT_{_idx}"
            _n = robot.getFromDef(_def)
            if _n is None:
                continue
            _pos = _n.getField("translation").getSFVec3f()
            # can on conveyor: z≈0.15; can on floor: z<0.10
            if not (0.0 < _pos[2] < 0.10):
                continue
            _spawn_x = _conveyor_tail_x()
            _n.getField("translation").setSFVec3f([_spawn_x, CAN_PICK_ZONE_WORLD[1], _FRONT_SPAWN_Z])
            _n.getField("rotation").setSFRotation([0.0, 0.0, 1.0, 0.0])
            _n.resetPhysics()
            print(f"[Premature] dropped can z={_pos[2]:.3f} → tail x={_spawn_x:.2f}", flush=True)
            break

    _move_ik(episode, "APPROACH_PLACE", place_above, 140)
    _move_ik(episode, "LOWER_PLACE", place_down, 120)
    _set_gripper(episode, True, GRIPPER_OPEN_PLACE_WAIT)
    _append_episode_outcome(episode, _tracked_can_name, _tracked_can)
    _write_place_complete()
    _move_ik(episode, "RETRACT", place_above, 100)
    _move_to(episode, "HOME", HOME_POSE, 260)

    # wrong_product: remove box, restore real can to conveyor
    if FAULT_SCENARIO == "wrong_product":
        _restore_can_remove_wrong(_wp_can_node, _wp_can_pos)

    if FAULT_SCENARIO == "unexpected_obstacle":
        _remove_obstacle()

    print(f"[Cam45-Anomaly] episode={episode} done", flush=True)


_sac_actor = _load_sac_actor()
if PW_MODE == "sac":
    _pw_agent()  # fail before the first episode on a wrong checkpoint

if ENABLE_MOTION_LOG and os.path.exists(MOTION_LOG):
    os.remove(MOTION_LOG)

_write_episode(-2)  # startup sentinel: camera won't record, eval_supervisor won't quit (-1 is "done")

for motor in joints:
    if hasattr(motor, "setVelocity"):
        max_velocity = motor.getMaxVelocity() if hasattr(motor, "getMaxVelocity") else JOINT_MAX_VELOCITY
        applied_velocity = min(JOINT_MAX_VELOCITY, max_velocity) if max_velocity > 0 else JOINT_MAX_VELOCITY
        motor.setVelocity(applied_velocity)

for _ in range(10):
    robot.step(timestep)

for ep in range(N_EPISODES):
    _run_episode(ep)
    # Paper May18 — supply sync: signal supervisor that episode finished
    # (any outcome). Supervisor recycles if no can at zone.
    _write_episode_done(ep, "episode_end")

_write_episode(-1)
_write_phase("IDLE")
print(f"[Cam45-Anomaly] all {N_EPISODES} episodes complete fault={FAULT_SCENARIO}", flush=True)

while robot.step(timestep) != -1:
    pass
