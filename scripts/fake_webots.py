#!/usr/bin/env python3
"""Runs an eval controller file against a small fake Webots (first-order P joints, one can). No Webots, for test_pw.py only.

  fake_webots.py <controller.py> <ipc_dir> <out.json>   constant alpha from FAKE_ALPHA
IPC paths "/tmp/..." of the controller are redirected to ipc_dir. out.json: hash of every motor command, gain commands,
TRANSIT (q, target) per step, outcomes, and whether pw_core was imported.
"""
import hashlib
import json
import os
import sys
import types
from pathlib import Path

ctrl, ipc, out = sys.argv[1:4]
ALPHA = os.environ.get("FAKE_ALPHA", "0.0")
DT = 0.008
ev, gains, transit = hashlib.sha256(), [], []
n_cmd = 0


def log(*a):
    global n_cmd
    n_cmd += 1
    ev.update(repr(a).encode())


class Sensor:
    def __init__(self, m): self.m = m
    def enable(self, _): pass
    def getValue(self): return self.m.q


class Motor:
    def __init__(self, name, q=0.0, lo=-6.28, hi=6.28):
        self.name, self.q, self.t, self.v, self.P, self.lo, self.hi = name, q, q, 3.14, 10.0, lo, hi
    def getName(self): return self.name
    def getPositionSensor(self): return Sensor(self)
    def getMaxVelocity(self): return 3.14
    def getMinPosition(self): return self.lo
    def getMaxPosition(self): return self.hi
    def setPosition(self, x): self.t = x; log(self.name, "pos", round(x, 9))
    def setVelocity(self, x): self.v = min(x, 3.14); log(self.name, "vel", round(x, 9))
    def setControlPID(self, p, i, d):
        self.P = p; gains.append([R.n, self.name, p, i, d]); log(self.name, "pid", p, i, d)
    def advance(self):
        self.q += max(-self.v, min(self.v, self.P * (self.t - self.q))) * DT


class Field:
    def __init__(self, v): self.v = v
    def getSFVec3f(self): return list(self.v)
    def setSFVec3f(self, v): self.v = list(v)
    def setSFRotation(self, v): pass


class Can:
    def __init__(self): self.f = {"translation": Field([0.0, 0.65, 0.15]), "rotation": Field([0, 0, 1, 0])}
    def getField(self, n): return self.f[n]
    def resetPhysics(self): pass


class Robot:
    def __init__(self):
        global R
        R = self
        names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
        home = [1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
        self.arm = [Motor(f"{x}_joint", q) for x, q in zip(names, home)]
        self.fingers = [Motor("finger_1_joint_1", 0.0, 0.0, 1.2)]
        self.devs, self.can, self.n, self.blocked, self.res = self.arm + self.fingers, Can(), 0, False, ("", -1)
    def getBasicTimeStep(self): return 8.0
    def getNumberOfDevices(self): return len(self.devs)
    def getDeviceByIndex(self, i): return self.devs[i]
    def getFromDef(self, name): return self.can if name == "PRODUCT" else None

    def step(self, _):
        self.n += 1
        assert self.n < 3_000_000, "fake sim did not finish"
        phase = Path(ipc, "eval_phase.txt").read_text() if Path(ipc, "eval_phase.txt").exists() else ""
        if phase == "TRANSIT":
            transit.append([[m.q for m in self.arm], [m.t for m in self.arm]])
        for m in self.devs:
            m.advance()
        closed = self.fingers[0].t > 0.6
        self.blocked = self.blocked and closed
        if closed and not self.blocked:
            self.can.f["translation"].v = [0.0, 0.65 * __import__("math").sin(self.arm[0].q), 0.3]
        Path(ipc, "cam45_risk_alpha.txt").write_text(ALPHA)
        claim = Path(ipc, "cam45_can_claim.json")
        if claim.exists():
            c = json.loads(claim.read_text()); claim.unlink(); self.res = (c["can_id"], c["episode"])
        for f in ("cam45_pick_complete.txt", "cam45_invalid_supply.json"):
            Path(ipc, f).unlink(missing_ok=True)
        if Path(ipc, "cam45_place_complete.txt").exists():
            Path(ipc, "cam45_place_complete.txt").unlink()
            self.can.f["translation"].v = [0.0, 0.65, 0.15]
            self.blocked = True
        Path(ipc, "cam45_can_status.json").write_text(json.dumps(
            {"CAN_AT_ZONE": True, "lead": "PRODUCT", "x": 0.0, "ready_token": 1, "reserved_can": self.res[0], "reserved_episode": self.res[1]}))
        ep = Path(ipc, "cam45_episode.txt")
        return -1 if ep.exists() and ep.read_text() == "-1" else 0


sys.modules["controller"] = types.SimpleNamespace(Supervisor=Robot)
src = Path(ctrl).read_text().replace('"/tmp/', f'"{ipc}/')
sys.argv = [ctrl]
sys.path.insert(0, str(Path(ctrl).parent))
code = 0
try:
    exec(compile(src, ctrl, "exec"), {"__name__": "__main__", "__file__": ctrl})
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else 1
    print(e.code, file=sys.stderr)
ofile = os.environ.get("CAM45_OUTCOME_FILE", f"{ipc}/cam45_episode_outcomes.jsonl")
json.dump({"exit": code, "hash": ev.hexdigest(), "n_cmd": n_cmd, "gains": gains, "transit": transit,
           "outcomes": Path(ofile).read_text() if Path(ofile).exists() else "", "pw_core_imported": "pw_core" in sys.modules,
           "final_P": [m.P for m in R.arm]}, open(out, "w"))
sys.exit(code)
