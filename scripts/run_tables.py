#!/usr/bin/env python3
"""Training tables and supply audit of the thesis, recomputed from the logs (results/train, results/test_*, results/dev).

  run_tables.py            writes reports/run_tables.json; refuses to overwrite it
  run_tables.py selftest   checks the counts against the values printed in the thesis appendix and chapter 5

train.s<k>: episodes in the checkpoint (pw_run.episodes_done) and in sac_s<k>.log.jsonl, mean return of the first and the
last 100 episodes, reached / total overall and per fault, and the can-gate line of results/train/s<k>/can_check.jsonl.
supply_audit.<block>: INVALID_SUPPLY episodes per cell (ep0 excluded, as score_f.rows) and their total.
"""
import json
import sys

import numpy as np

from score_f import P

FAULTS = ("nominal", "weak", "jerky", "pause", "vibration")
BLOCKS = ("dev", "test_b", "test_a", "test_c")


def train(k: int) -> dict:
    import torch
    ck = torch.load(P / f"results/train/sac_s{k}.pt", map_location="cpu", weights_only=False)
    log = [json.loads(l) for l in (P / f"results/train/sac_s{k}.log.jsonl").read_text().splitlines() if l.strip()]
    ret = np.array([r["return"] for r in log])
    gate = [json.loads(l) for l in (P / f"results/train/s{k}/can_check.jsonl").read_text().splitlines() if '"pass"' in l][0]
    return {"episodes_checkpoint": ck["pw_run"]["episodes_done"], "episodes_log": len(log),
            "return_first100": round(float(ret[:100].mean()), 1), "return_last100": round(float(ret[-100:].mean()), 1),
            "reached": [sum(r["reached"] for r in log), len(log)],
            "per_fault": {f: [sum(r["reached"] for r in log if r["fault"] == f), sum(r["fault"] == f for r in log)] for f in FAULTS},
            "can_gate": {"picks_checked": gate["picks_checked"], "knocked": len(gate["knocked"]), "min_gap": gate["min_gap"],
                         "invalid_supply": gate["invalid_supply"], "pass": gate["pass"]}}


def audit(block: str) -> dict:
    cells = {}
    for f in sorted((P / "results" / block).glob("*/*/outcomes.jsonl")):
        rs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        cells[f"{f.parent.parent.name}/{f.parent.name}"] = sum(r["episode"] > 0 and str(r.get("note", "")).startswith("INVALID_SUPPLY") for r in rs)
    return {"cells": len(cells), "invalid_supply_total": sum(cells.values()), "nonzero": {c: n for c, n in cells.items() if n}}


def compute() -> dict:
    return {"train": {f"s{k}": train(k) for k in (1, 2, 3)}, "supply_audit": {b: audit(b) for b in BLOCKS}}


def selftest(r: dict):
    thesis = {1: (-561.6, -422.0, 525, 126, (101, 111), (85, 115), (116, 118), (97, 130), 477, 0),
              2: (-692.7, -464.8, 530, 112, (105, 107), (86, 111), (122, 122), (105, 148), 471, 0),
              3: (-596.3, -427.9, 522, 120, (114, 120), (86, 125), (114, 114), (88, 121), 464, 2)}
    for k, (r0, r1, reached, nom, weak, jerky, pause, vib, picks, knocked) in thesis.items():
        t = r["train"][f"s{k}"]
        assert t["episodes_checkpoint"] == t["episodes_log"] == 600, t
        assert (t["return_first100"], t["return_last100"], t["reached"][0]) == (r0, r1, reached), t
        pf = t["per_fault"]
        assert pf["nominal"] == [nom, nom] and [tuple(pf[f]) for f in FAULTS[1:]] == [weak, jerky, pause, vib], pf
        assert (t["can_gate"]["picks_checked"], t["can_gate"]["knocked"]) == (picks, knocked), t["can_gate"]
    a = r["supply_audit"]
    assert a["test_b"] == {"cells": 42, "invalid_supply_total": 0, "nonzero": {}}, a["test_b"]
    assert a["test_a"]["cells"] == 30 and a["test_a"]["nonzero"] == {"off/pause": 2}, a["test_a"]
    print("run_tables selftest: every count equals the thesis tables")


if __name__ == "__main__":
    out = P / "reports/run_tables.json"
    res = compute()
    if sys.argv[1:] == ["selftest"]:
        selftest(res)
    elif out.exists():
        sys.exit(f"{out} exists; remove it to rewrite")
    else:
        out.write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
