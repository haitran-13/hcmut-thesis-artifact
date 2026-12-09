#!/usr/bin/env python3
"""Offline checks of step 7 (no Webots, no training run, no scoring). Controllers run against scripts/fake_webots.py.

  PYTHONDONTWRITEBYTECODE=1 python3 scripts/test_pw.py
"""
import ast
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(P / "webots/controllers/eval_ctrl_pw"), str(P / "sac"), str(P / "scripts")]
import pw_core as pc  # noqa: E402

ORIG = P / "webots/controllers/eval_ctrl_anomaly/eval_ctrl_anomaly.py"
NEW = P / "webots/controllers/eval_ctrl_pw/eval_ctrl_pw.py"
Q_NOM = np.load(P / "q_nom.npy")
TMP = tempfile.mkdtemp(prefix="pw_test_")
_n = 0


def sim(ctrl: Path, alpha=0.0, n=3, fake=None, **env) -> dict:
    global _n
    _n += 1
    d = Path(TMP, f"r{_n}")
    d.mkdir()
    e = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "PYTHONDONTWRITEBYTECODE": "1", "FAKE_ALPHA": str(alpha),
         "CAM45_NOMINAL_EPISODES": str(n), "CAM45_JOINT_MAX_VELOCITY": "15", "CAM45_ENABLE_MOTION_LOG": "0",
         "CAM45_GRIPPER_OPEN_PLACE_WAIT": "12", **{k: str(v) for k, v in env.items()}}
    r = subprocess.run([sys.executable, str(fake or P / "scripts/fake_webots.py"), str(ctrl), str(d), str(d / "out.json")],
                       env=e, capture_output=True, text=True)
    out = json.load(open(d / "out.json")) if (d / "out.json").exists() else {"exit": r.returncode}
    out["stdout"], out["stderr"], out["rc"] = r.stdout, r.stderr, r.returncode
    out["rows"] = [json.loads(l) for l in out.get("outcomes", "").splitlines()]
    return out


def funcs(path: Path) -> tuple[dict, list]:
    src = path.read_text()
    tree = ast.parse(src)
    lines = src.splitlines()
    out, rest = {}, list(lines)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = "\n".join(lines[node.lineno - 1:node.end_lineno])
            for i in range(node.lineno - 1, node.end_lineno):
                rest[i] = None
    return out, [l for l in rest if l is not None]


def test_diff_scope():
    fo, mo = funcs(ORIG)
    fn, mn = funcs(NEW)
    changed = {k for k in fo if fo[k] != fn.get(k)}
    assert changed == {"_append_episode_outcome", "_transit_with_fault", "_run_episode"}, changed
    assert set(fn) - set(fo) == {"_pw_begin_episode", "_pw_tag", "_pw_agent", "_pw_credit", "_pw_push", "_pw_close_step",
                                 "_pw_sac_delta", "_pw_target", "_pw_end"}, set(fn) - set(fo)
    assert not set(fo) - set(fn)
    removed = [l[2:] for l in difflib.ndiff(mo, mn) if l.startswith("- ")]
    assert len(removed) == 1 and removed[0].startswith("_VALID_FAULTS"), removed
    for name in changed:
        gone = [l[2:].strip() for l in difflib.ndiff(fo[name].splitlines(), fn[name].splitlines()) if l.startswith("- ")]
        assert gone == (["_set_joints(_apply_residual_to_target(base_target, alpha))"] if name == "_transit_with_fault" else []), (name, gone)
    print("diff: only _append_episode_outcome, _transit_with_fault, _run_episode changed; 1 original line replaced in them, "
          "1 at module level (_VALID_FAULTS); 9 new _pw_ functions")


def test_flag_off():
    off = {"CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC": 1}
    sac = {"CAM45_USE_RESIDUAL_SAC": 1, "CAM45_SAC_EMERGENCY_ALPHA": 0.6, "CAM45_SAC_EMERGENCY_CONSEC": 5}
    cases = [(f, a, e) for f in ("nominal", "vibration", "jerky", "pause", "speed", "premature")
             for a, e in ((0.0, {}), (0.7, off), (0.5, sac), (0.7, sac))]
    for fault, alpha, env in cases:
        a, b = sim(ORIG, alpha, FAULT_SCENARIO=fault, **env), sim(NEW, alpha, FAULT_SCENARIO=fault, **env)
        assert a["rc"] == b["rc"] == 0, (fault, alpha, a["stderr"][-300:], b["stderr"][-300:])
        assert a["hash"] == b["hash"] and a["n_cmd"] == b["n_cmd"], (fault, alpha, env)
        assert a["outcomes"] == b["outcomes"] and a["outcomes"], (fault, alpha, env)
        assert not b["pw_core_imported"] and "[Cam45-PW]" not in b["stdout"], (fault, alpha)
    print(f"flag off: {len(cases)} runs identical to eval_ctrl_anomaly (every motor command, outcomes); pw_core not imported")


def test_units():
    base, q = pc.Q_STAR + [0.5, -0.1, 0.0, 0.2, -0.4, 0.05], pc.Q_STAR + [0.2, -0.3, 0.1, 0.0, 0.0, 0.1]
    assert np.allclose(pc.gm_delta(base), [-0.3, 0.1, 0.0, -0.2, 0.3, -0.05]) and np.allclose(pc.gm_delta(pc.Q_STAR), 0)
    assert np.allclose(pc.oracle_delta(q), [-0.3, 0.3, 0, 0, 0, 0]) and np.allclose(pc.oracle_delta(pc.Q_STAR), 0)
    d6 = pc.oracle6_delta(q + [0, 0, 0, 0.1, -0.1, 0])
    assert np.allclose(d6, [-0.3, 0.3, -0.3, -0.3, 0.3, -0.3]) and np.allclose(pc.oracle6_delta(pc.Q_STAR), 0)
    assert np.allclose(pc.oracle_delta(q + [0, 0, 0.1, 0.1, -0.1, 0]), [-0.3, 0.3, 0, 0, 0, 0])  # unchanged: joints 0, 1 only
    assert np.allclose(pc.gq_delta(pc.Q_STAR + [0.5, -0.1, 0.0, 0.2, -0.4, 0.05]), [-0.3, 0.1, 0.0, -0.2, 0.3, -0.05])
    assert np.allclose(pc.gq_delta(pc.Q_STAR), 0)
    assert np.allclose(pc.gm_delta(pc.Q_STAR + 1), -0.3) and np.allclose(pc.oracle6_delta(pc.Q_STAR + 0.01), -0.3)
    assert [pc.gate(False, .19), pc.gate(False, .20), pc.gate(True, .13), pc.gate(True, .12)] == [False, True, True, False]
    hist = [q - pc.Q_STAR] * 4
    ob = pc.obs(q, hist, np.full(6, .5), 30, .7, Q_NOM)
    assert ob.shape == (pc.OBS_DIM,) and np.allclose(ob[:6], q) and np.allclose(ob[6:30], np.tile(q - pc.Q_STAR, 4))
    assert np.allclose(ob[30:36], .5) and np.isclose(ob[36], .1) and np.isclose(ob[37], .7) and np.allclose(ob[38:], q - Q_NOM[30])
    src = NEW.read_text()
    body = src[src.index("def _pw_sac_delta"):src.index("def _pw_target")]
    assert not re.search(r"can_|_read_can|CAN_", body) and "can" not in Path(pc.__file__).read_text().split("def obs")[1].split("def track")[0].replace("No can position", "")
    q0, qm, q1 = Q_NOM[10], Q_NOM[9], Q_NOM[11] + 0.01
    want = -(np.linalg.norm(q1 - Q_NOM[11]) + 0.01 * 0.04 + pc.LAMBDA_ACC * np.sum(((q1 - 2 * q0 + qm) / 0.008 ** 2) ** 2)) / 0.1
    assert np.isclose(pc.reward(q1, q0, qm, 10, 0.04, Q_NOM), want) and np.isclose(pc.reward(q1, q0, None, 10, 0, Q_NOM), -np.linalg.norm(q1 - Q_NOM[11]) / .1)
    import v8_rules as v8
    r = np.random.default_rng(0)
    for k_end in (40, 25, 299):
        qs = pc.Q_STAR + np.cumsum(r.normal(0, .02, (k_end + 1, 6)), 0)
        j = v8.Jd8(Q_NOM, 300)
        j.first(qs[0])
        mine = float(np.linalg.norm(qs[0] - Q_NOM[0]))
        for k in range(k_end):
            assert np.isclose(j.step(qs[k + 1], k), pc.track(qs[k + 1], k, Q_NOM))
            mine += pc.track(qs[k + 1], k, Q_NOM)
        assert np.isclose(j.tail(qs[k_end], k_end), pc.tail(qs[k_end], k_end, Q_NOM))
        assert np.isclose(j.sum, mine + pc.tail(qs[k_end], k_end, Q_NOM))
    box = {"weak": (.1, .6), "jerky": (3, 15), "pause": (20, 90), "vibration": (.1, .5)}
    seen = {f: set() for f in box}
    for e in range(2000):
        for f, (lo, hi) in box.items():
            v = pc.draw_param(71, e, f)
            assert v == pc.draw_param(71, e, f) and lo <= v <= hi and isinstance(v, int if f in ("jerky", "pause") else float), (f, v)
            seen[f].add(v)
    assert seen["jerky"] == set(range(3, 16)) and seen["pause"] == set(range(20, 91))
    assert pc.draw_param(71, 1, "weak") != pc.draw_param(72, 1, "weak") and pc.draw_param(71, 1, "weak") != pc.draw_param(71, 2, "weak")
    mix = [pc.draw_fault(301, e) for e in range(5000)]
    assert mix == [pc.draw_fault(301, e) for e in range(5000)] and all(abs(mix.count(f) / 5000 - .2) < .03 for f in ("nominal",) + pc.FAULTS)
    from sac_agent import SACAgent
    import torch
    ag = SACAgent(obs_dim=44, act_dim=6, action_scale=1.0)
    torch.nn.init.zeros_(ag.actor.mean_head.weight), torch.nn.init.zeros_(ag.actor.mean_head.bias)
    assert np.allclose(ag.select_action(np.random.default_rng(1).normal(size=44), deterministic=True), 0)
    print("units: gate, Gm, oracle, obs 44 without can position, reward, Jd8 equivalence, draws (deterministic, in range, "
          "branch-free), zero initial mean: OK")


def test_weak_restore():
    for alpha, env, note in ((0.0, {}, ""), (0.7, {"CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC": 1}, "abort_after_transit:baseline_failsafe")):
        r = sim(NEW, alpha, FAULT_SCENARIO="weak", CAM45_FAULT_WEAK_GAIN=0.3, **env)
        assert r["rc"] == 0 and len(r["rows"]) == 3 and all(x["note"] == note for x in r["rows"]), (r["stderr"][-300:], r["rows"])
        assert [g[2] for g in r["gains"]] == [3.0, 3.0, 10.0, 10.0] * 3, r["gains"]
        assert {g[1] for g in r["gains"]} == {"shoulder_pan_joint", "shoulder_lift_joint"} and r["final_P"] == [10.0] * 6
    a, b = sim(NEW, FAULT_SCENARIO="nominal"), sim(NEW, FAULT_SCENARIO="weak", CAM45_FAULT_WEAK_GAIN=1.0)
    assert np.array_equal(np.array(a["transit"]), np.array(b["transit"]))
    print("weak: P x s on joints 0, 1 and back to 10 after normal exit and after abort; s = 1.0 equals nominal")


def test_modes():
    fs = {"CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC": 1}
    r = sim(NEW, 0.5, FAULT_SCENARIO="weak", PW_MODE="oracle", **fs)
    assert r["rc"] == 0 and r["transit"], r["stderr"][-300:]
    for q, t in r["transit"][1:]:
        assert np.allclose(t, pc.Q_STAR + 0.5 * pc.oracle_delta(q), atol=1e-9)
    r = sim(NEW, 0.5, n=1, FAULT_SCENARIO="jerky", PW_MODE="gm", **fs)  # one episode: list index = TRANSIT step
    hold = 0
    for k, (q, t) in enumerate(r["transit"]):
        if k % 10 >= 5:
            assert np.allclose(t, np.asarray(q) + 0.5 * pc.gm_delta(q), atol=1e-9), k
            hold += 1
    assert hold
    w = sim(NEW, 0.5, FAULT_SCENARIO="weak", PW_MODE="gm", **fs)
    assert all(np.allclose(t, pc.Q_STAR) for _, t in w["transit"]), "Gm on weak"
    low = sim(NEW, 0.1, FAULT_SCENARIO="weak", PW_MODE="oracle", **fs)
    assert all(np.allclose(t, pc.Q_STAR) for _, t in low["transit"]), "gate closed must leave the base target"
    for alpha, on in ((0.5, True), (0.1, False)):  # one episode: list index = TRANSIT step
        r = sim(NEW, alpha, n=1, FAULT_SCENARIO="jerky", PW_MODE="oracle6", **fs)
        assert r["rc"] == 0 and r["transit"] and "mode=oracle6" in r["stdout"], r["stderr"][-300:]
        for k, (q, t) in enumerate(r["transit"]):
            b = pc.Q_STAR if k % 10 < 5 else np.asarray(q)
            assert np.allclose(t, b + alpha * pc.oracle6_delta(q) if on else b, atol=1e-9), (alpha, k)
    for alpha, on in ((0.5, True), (0.1, False)):  # one episode: list index = TRANSIT step
        r = sim(NEW, alpha, n=1, FAULT_SCENARIO="pause", PW_MODE="gq", **fs)
        assert r["rc"] == 0 and len(r["transit"]) > 55 and "mode=gq" in r["stdout"], r["stderr"][-300:]
        freeze = np.asarray(r["transit"][20][0])
        for k, (q, t) in enumerate(r["transit"]):
            b = freeze if 20 <= k < 50 else pc.Q_STAR
            assert np.allclose(t, b + alpha * pc.gq_delta(q) if on else b, atol=1e-9), (alpha, k)
    print("modes: Gm, gq, oracle and oracle6 targets match the registration; closed gate leaves a_base; Gm = 0 on weak (a_base = q*)")


def test_stop_090():
    """0.90 x 8 on the controller: alpha >= 0.90 from TRANSIT step 40 for FAKE_RUN steps."""
    fake = Path(TMP, "fake_run.py")
    src = (P / "scripts/fake_webots.py").read_text()
    line = 'Path(ipc, "cam45_risk_alpha.txt").write_text(ALPHA)'
    assert src.count(line) == 1
    fake.write_text(src.replace(line, 'Path(ipc, "cam45_risk_alpha.txt").write_text("0.90" if 40 <= len(transit) < 40 + int(os.environ["FAKE_RUN"]) else "0.0")'))
    fs = {"CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC": 1, "CAM45_BASELINE_FAILSAFE_ALPHA": 0.90, "CAM45_BASELINE_FAILSAFE_CONSEC": 8,
          "CAM45_FAILSAFE_GRACE_STEPS": 35, "CAM45_FAILSAFE_MIN_TRANSIT_STEP": 20}
    for mode in ({}, {"PW_MODE": "gq"}):
        r = sim(NEW, n=1, fake=fake, FAKE_RUN=7, FAULT_SCENARIO="nominal", **fs, **mode)
        assert r["rc"] == 0 and r["rows"][0]["note"] == "" and "failsafe triggered" not in r["stdout"] and len(r["transit"]) > 48, (mode, r["stderr"][-300:])
        r = sim(NEW, n=1, fake=fake, FAKE_RUN=8, FAULT_SCENARIO="nominal", **fs, **mode)
        assert r["rc"] == 0 and r["rows"][0]["note"] == "abort_after_transit:baseline_failsafe", (mode, r["rows"])
        assert "baseline failsafe triggered step=47 alpha=0.900 consec=8" in r["stdout"], (mode, r["stdout"][-400:])
    print("stop 0.90 x 8: 7 steps at alpha 0.90 do not stop, 8 stop, with and without gq")


def test_rand_and_sac():
    seed = {"CAM45_CONVEYOR_SEED": 71, "PW_RAND": 1}
    a = sim(NEW, 0.0, n=4, FAULT_SCENARIO="pause", **seed)
    b = sim(NEW, 0.5, n=4, FAULT_SCENARIO="pause", PW_MODE="gm", CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC=1, **seed)
    want = [pc.draw_param(71, e, "pause") for e in range(4)]
    assert [x["pw_fp"] for x in a["rows"]] == [x["pw_fp"] for x in b["rows"]] == want
    assert sum("rand seed=71" in l for l in a["stdout"].splitlines()) == 4
    pt = Path(TMP, "sac_t.pt")
    tr = sim(NEW, 0.5, n=45, FAULT_SCENARIO="mix", CAM45_CONVEYOR_SEED=301, PW_MODE="sac", PW_TRAIN=1, PW_OUT=pt, PW_SEED=1)
    assert tr["rc"] == 0 and len(tr["rows"]) == 45, tr["stderr"][-500:]
    assert [x["fault"] for x in tr["rows"]] == [pc.draw_fault(301, e) for e in range(45)]
    log = [json.loads(l) for l in pt.with_suffix(".log.jsonl").read_text().splitlines()]
    assert len(log) == 45 and log[-1]["buffer"] > 2000 and log[-1]["sac_alpha"] < 0.999, log[-1]
    import torch
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    assert ck["pw"]["obs"] == 44 and ck["pw_run"]["episodes_done"] == 45
    ev = sim(NEW, 0.5, n=2, FAULT_SCENARIO="weak", PW_MODE="sac", PW_POLICY=pt, CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC=1)
    assert ev["rc"] == 0 and "policy ok" in ev["stdout"], ev["stderr"][-300:]
    ck["pw"] = {**ck["pw"], "obs": 16}
    bad = Path(TMP, "sac_bad.pt")
    torch.save(ck, bad)
    x = sim(NEW, 0.5, n=1, FAULT_SCENARIO="weak", PW_MODE="sac", PW_POLICY=bad)
    assert x["exit"] != 0 and "tag" in x["stderr"] and not x["rows"], (x["exit"], x["stderr"][-200:])
    print("rand and SAC: same draw across branches, logged per episode; 45-episode train loop with updates, checkpoint "
          "reloads, wrong tag refused")


def test_policies():
    """Appendix A6: each trained checkpoint loads through the controller's own _pw_agent and _pw_tag (PW_MODE=sac, not train)."""
    src = funcs(NEW)[0]
    rng = np.random.default_rng(0)
    obs = [pc.obs(q, [q - pc.Q_STAR] * 4, rng.uniform(-1, 1, 6), k, a, Q_NOM)
           for q, k, a in ((Q_NOM[0], 0, 0.0), (Q_NOM[30] + 0.1, 30, 0.5), (rng.normal(Q_NOM[-1], 0.3), 120, 1.0))]
    for k in (1, 2, 3):
        pt = P / f"results/train/sac_s{k}.pt"
        g = {"np": np, "Path": Path, "_pc": pc, "_pw": {"agent": None}, "PW_SEED": 0, "PW_TRAIN": False, "PW_POLICY": str(pt),
             "PW_QNOM": str(P / "q_nom.npy")}
        exec(src["_pw_tag"] + "\n" + src["_pw_agent"], g)
        ag = g["_pw_agent"]()
        for ob in obs:
            assert ob.shape == (44,)
            u = np.asarray(ag.select_action(ob, deterministic=True), float)
            assert u.shape == (6,) and np.isfinite(u).all() and (np.abs(u) <= 1).all(), (k, u)
            assert np.array_equal(u, ag.select_action(ob, deterministic=True)), k
        print(f"policy s{k}: tag ok, ag.load ok, u = {np.round(u, 3).tolist()} on the last test observation")
    print("policies: 3 checkpoints load as PW_MODE=sac, deterministic u is 6-d, finite, in [-1, 1], repeatable")


SUP_DRIVER = r'''
import json, os, sys, types
from pathlib import Path
path, ipc, out = sys.argv[1:4]
sets = []
class F:
    def __init__(s, n, v): s.n, s.v = n, v
    def getSFVec3f(s): return list(s.v)
    def setSFVec3f(s, v): s.v = list(v); sets.append([T[0], s.n, [round(x, 9) for x in v]])
    def setSFRotation(s, v): sets.append([T[0], s.n, [round(x, 9) for x in v]])
    def setSFFloat(s, v): s.v = v; sets.append([T[0], s.n, v])
    def getSFFloat(s): return s.v
class N:
    def __init__(s, name): s.name, s.f = name, {}
    def getField(s, k): return s.f.setdefault(k, F(s.name + "." + k, [0.0, 0.0, 0.0] if k == "translation" else 0.0))
    def getOrientation(s): return [1, 0, 0, 0, 1, 0, 0, 0, 1]
    def resetPhysics(s): sets.append([T[0], s.name, "reset"])
T = [0]
nodes = {n: N(n) for n in ["FRONT_CONVEYOR", "BACK_CONVEYOR", "PRODUCT", "PRODUCT_2", "PRODUCT_3", "PRODUCT_4"]}
class Sup:
    def __init__(s): pass
    def getBasicTimeStep(s): return 8.0
    def getFromDef(s, n): return nodes.get(n)
    def step(s, _):
        T[0] += 1
        if T[0] > 6000: return -1
        if nodes["FRONT_CONVEYOR"].getField("speed").v:
            for k in ("PRODUCT", "PRODUCT_2", "PRODUCT_3", "PRODUCT_4"):
                f = nodes[k].getField("translation"); f.v = [f.v[0] - 0.002, f.v[1], f.v[2]]
        if T[0] % 900 == 300: Path(ipc, "cam45_pick_complete.txt").write_text("x")
        if T[0] % 900 == 600:
            lead = min((nodes[k] for k in nodes if k.startswith("PRODUCT")), key=lambda n: abs(n.f["translation"].v[0]))
            lead.f["translation"].v = [0.0, -0.65, 0.2]
            Path(ipc, "cam45_place_complete.txt").write_text("x")
        return 0
sys.modules["controller"] = types.SimpleNamespace(Supervisor=Sup)
src = Path(path).read_text().replace('"/tmp/', '"' + ipc + '/')
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})
json.dump(sets, open(out, "w"))
'''


def test_supervisor():
    base = P / "webots/controllers/conveyor_supervisor_c4/conveyor_supervisor_c4.py"
    new = P / "webots/controllers/conveyor_supervisor_pw/conveyor_supervisor_pw.py"
    runs = []
    for path, trace, seed in ((base, "0", ""), (new, "0", ""), (new, "1", "")):  # unseeded: A1 is off
        d = Path(tempfile.mkdtemp(dir=TMP))
        r = subprocess.run([sys.executable, "-c", SUP_DRIVER, str(path), str(d), str(d / "o.json")], capture_output=True, text=True,
                           env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1", "CAM45_CONVEYOR_SEED": seed, "CAM45_CAN_TRACE": trace})
        assert r.returncode == 0, r.stderr[-500:]
        runs.append((json.load(open(d / "o.json")), r.stdout))
    assert runs[0][0] == runs[1][0] == runs[2][0] and len(runs[0][0]) > 50 and "recycled" in runs[0][1]
    assert runs[0][1] == runs[1][1] and "TRACE s=" not in runs[1][1]
    assert "TRACE s=" in runs[2][1] and re.search(r"READY can=\S+ .*pos=\(.*lost=\d+", runs[2][1])
    print(f"supervisor: {len(runs[0][0])} scene commands identical with TRACE off and on; log format read by the can check")


SPACE_DRIVER = SUP_DRIVER.split("sys.modules[")[0] + r'''
xs, lead_z = json.loads(sys.argv[4]), float(sys.argv[5])
sys.modules["controller"] = types.SimpleNamespace(Supervisor=Sup)
src = Path(path).read_text().replace('"/tmp/', '"' + ipc + '/').replace('if __name__ == "__main__":', "if False:")
g = {"__name__": "sup", "__file__": path}
exec(compile(src, path, "exec"), g)
S = g["ConveyorSupervisor"]()
for p, x in zip(S.products, xs):
    p.translation.v = [x, 0.65, lead_z if x == 0.0 else 0.15]
sets.clear()
S.step()
json.dump({"x": [p.position()[0] for p in S.products], "sets": sets}, open(out, "w"))
'''


def space(xs, seed="11", trace="0", lead_z=0.211):
    d = Path(tempfile.mkdtemp(dir=TMP))
    new = P / "webots/controllers/conveyor_supervisor_pw/conveyor_supervisor_pw.py"
    r = subprocess.run([sys.executable, "-c", SPACE_DRIVER, str(new), str(d), str(d / "o.json"), json.dumps(xs), str(lead_z)],
                       capture_output=True, text=True, env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1",
                                                            "CAM45_CONVEYOR_SEED": seed, "CAM45_CAN_TRACE": trace})
    assert r.returncode == 0, r.stderr[-500:]
    o = json.load(open(d / "o.json"))
    return o["x"], o["sets"], r.stdout


def test_spacing():
    far = [2.0, 2.5]
    x, _, log = space([0.0, 0.142, *far])
    assert np.allclose(x, [0.0, 0.20, *far]) and log.count("SPACED") == 1 and "gap was 0.142" in log, x
    for gap in (0.20, 0.25):
        x, _, log = space([0.0, gap, *far])
        assert np.allclose(x, [0.0, gap, *far]) and "SPACED" not in log, (gap, x)
    x, _, log = space([0.0, 0.14, 0.25, 0.75])
    assert np.allclose(x, [0.0, 0.20, 0.40, 0.75]) and log.count("SPACED") == 2, x
    x, _, log = space([0.0, 0.142, *far], seed="")
    assert np.allclose(x, [0.0, 0.142, *far]) and "SPACED" not in log, x
    x, _, log = space([0.0, 0.142, *far], lead_z=0.275)
    assert np.allclose(x, [0.0, 0.142, *far]) and "SPACED" not in log, x
    for xs in ([0.0, 0.142, *far], [0.0, 0.14, 0.25, 0.75], [0.0, 0.25, *far]):
        a, b = space(xs, trace="0"), space(xs, trace="1")
        assert a[0] == b[0] and a[1] == b[1], xs
    _, _, log = space([0.0, 0.142, *far], trace="1")
    assert "SPACED" in log and re.search(r"READY can=\S+ .*pos=\(.*lost=\d+", log) and log.index("SPACED") < log.index("READY")
    print("spacing: 0.142 to 0.20, >= 0.20 untouched, chain moved in turn, none without seed or with a lifted lead; "
          "scene commands equal with TRACE off and on; READY format kept")


def test_last_done():
    fn, _ = funcs(NEW)
    for reached in (True, False):
        pushed = []
        ag = type("A", (), {"push": lambda s, *t: pushed.append(t), "should_update": lambda s: False})()
        q = pc.Q_STAR + 0.01
        st = {"qs": [q, q], "hist": [q - pc.Q_STAR] * 4, "prev": np.zeros(6), "act2": 0.0, "k": 1, "alpha": 0.5, "carry": 0.0, "ret": 0.0,
              "gated": 1, "pending": [np.zeros(44), np.zeros(6), 0.0, None, 0.0]}
        g = {"np": np, "_pc": pc, "PW_TRAIN": True, "PW_OUT": "", "_transit_reached": reached, "_current_q": lambda: q,
             "_pw": {"agent": ag, "ep": st, "q_nom": Q_NOM}}
        for name in ("_pw_credit", "_pw_push", "_pw_close_step", "_pw_end"):
            exec(fn[name], g)
        g["_pw_end"](1)
        assert len(pushed) == 1 and pushed[0][4] == 1.0, (reached, pushed)
    print("last transition: done = 1 when reached and on timeout")


def dry(phase: str, **env) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(P / "scripts/run_pw.sh"), phase], capture_output=True, text=True,
                          env={**os.environ, "DRY": "1", **env})


def test_dry():
    on = ["on_s1", "on_s2", "on_s3"]
    br7 = ("c", "off", "off90", "gq90", *on)
    f6 = ("nominal", "weak", "jerky", "pause", "vibration", "speed")
    want = {"f0": (5, {"ref", "c"}, {"none", "11"}, {5}), "f1": (16, {"c", "off", "gm", "oldsac", "oracle"}, {"11"}, {10}),
            "f1b": (8, {"c", "off", "gm", "oracle6"}, {"11"}, {20}), "f1c": (8, {"c", "off", "gm", "gq"}, {"12"}, {20, 40}),
            "f2": (16, {"c", "off", "off90", "gq90"}, {"13"}, {20, 40}),
            "train": (3, {"onn_s1", "onn_s2", "onn_s3"}, {"301", "302", "303"}, {600}),
            "dev": (42, set(br7), {"61"}, {20}), "test_b": (42, set(br7), {"71"}, {40}),
            "test_a": (30, {"c", "off", *on}, {"none"}, {40, 80})}
    for phase, (n, br, seeds, ns) in want.items():
        r = dry(phase)
        assert r.returncode == 0 and f"DRY cells={n}" in r.stdout, (phase, r.stdout[-300:], r.stderr[-300:])
        rows = [dict(x.split("=", 1) for x in l.split() if "=" in x) for l in r.stdout.splitlines() if l.startswith("cell=")]
        assert len(rows) == n and len({x["cell"] for x in rows}) == n, phase
        assert {x["branch"] for x in rows} == br and {x["seed"] for x in rows} == seeds and {int(x["N"]) for x in rows} == ns, phase
        for x in rows:
            assert int(x["episodes"]) == int(x["N"]) + (phase != "train"), x
            assert x["world"] == {("ref", True): "eval_c4", ("ref", False): "dev_c4"}.get((x["branch"], x["seed"] == "none"),
                                                                                       "eval_pw" if x["seed"] == "none" else "dev_pw"), x
            if phase in ("dev", "test_b", "test_a"):
                assert ("PW_RAND" in x) == (phase != "test_a" and x["scenario"] not in ("nominal", "speed")), x
        if phase == "f1":
            assert {x.get("CAM45_FAULT_WEAK_GAIN") for x in rows} == {None, "0.5", "0.3", "0.15"}
        if phase == "f1b":
            assert [(x["cell"], x["scenario"], x["branch"]) for x in rows] == [(f"f1b/{f}_{b}", f, b) for f in ("jerky", "pause") for b in ("c", "off", "gm", "oracle6")]
        if phase == "f1c":
            assert [(x["cell"], x["scenario"], x["branch"], x["N"]) for x in rows] == [(f"f1c/{f}_{b}", f, b, n) for f, n in (("jerky", "20"), ("pause", "40"))
                                                                                         for b in ("c", "off", "gm", "gq")]
        if phase == "f2":
            assert [(x["cell"], x["scenario"], x["branch"], x["N"]) for x in rows] == [(f"f2/{f}_{b}", f, b, n) for f, n in (("nominal", "20"), ("jerky", "20"), ("pause", "40"), ("speed", "20"))
                                                                                        for b in ("c", "off", "off90", "gq90")]
            sh = (P / "scripts/run_pw.sh").read_text()
            assert "    off90) fs=1; fsa=0.90; fsc=8; mode_line=- ;;\n" in sh and "    gq90) fs=1; fsa=0.90; fsc=8; pw=(PW_MODE=gq) ;;\n" in sh
            assert all(v in sh for v in ("CAM45_BASELINE_FAILSAFE_WHEN_NO_SAC=$fs", "CAM45_BASELINE_FAILSAFE_ALPHA=$fsa", "CAM45_BASELINE_FAILSAFE_CONSEC=$fsc"))
        if phase in ("dev", "test_b"):
            assert [(x["cell"], x["scenario"], x["branch"]) for x in rows] == [(f"{phase}/{b}/{f}", f, b) for b in br7 for f in f6], phase
        if phase == "test_a":
            assert sum(x["N"] == "80" for x in rows) == 5 and all(x["N"] == "80" or x["scenario"] != "nominal" for x in rows)
            assert [(x["cell"], x["scenario"], x["branch"]) for x in rows] == [(f"test_a/{b}/{f}", f, b) for b in ("c", "off", *on) for f in f6]
            assert all(x.get("CAM45_FAULT_SPEED_VEL") == "0.5" for x in rows if x["scenario"] == "speed")
    bad = Path(TMP, "bad_sha.txt")
    bad.write_text("0" * 64 + "  q_nom.npy\n")
    r = dry("f0", SHA_FILE=str(bad))
    assert r.returncode == 1 and "STOP: sha256" in r.stdout and "cell=" not in r.stdout
    print("DRY: cells, branches, seeds, N and worlds of all 9 phases match the registration; sha256 mismatch stops")


if __name__ == "__main__":
    for t in (test_diff_scope, test_units, test_flag_off, test_weak_restore, test_modes, test_stop_090, test_rand_and_sac, test_policies, test_supervisor, test_spacing, test_last_done, test_dry):
        t()
    print("ALL OFFLINE CHECKS PASSED")
