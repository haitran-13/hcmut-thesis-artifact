#!/usr/bin/env python3
"""Gate openings on nominal training episodes (appendix note of tab:app_train).

  train_nominal_gate.py   writes reports/train_nominal_gate.json

Per seed: nominal episodes, episodes whose gate opened (log field gated > 0), the TRANSIT step of the first opening
(latch 0.20/0.12 with the one-step lag, as thesis_numbers.first_open), episodes gated while the replay buffer was
below the 2000-step warm-up, and the split by episode index (< 300, >= 300).
"""
import json
from pathlib import Path

import numpy as np

from score_f import P, transit
from thesis_numbers import first_open

WARMUP = 2000  # eval_ctrl_pw._pw_agent: SACAgent(..., warmup_steps=2000)


def seed(s: int) -> dict:
    log = [json.loads(l) for l in (P / f"results/train/sac_s{s}.log.jsonl").read_text().splitlines()]
    nom = [r for r in log if r["fault"] == "nominal"]
    gated = [r for r in nom if r["gated"] > 0]
    fo = [first_open(transit(P / f"results/train/s{s}", r["ep"], "alpha")) for r in gated]
    fo = [k for k in fo if k is not None]
    return {"nominal": len(nom), "gated": len(gated), "gated_in_warmup": sum(r["buffer"] - r["gated"] < WARMUP for r in gated),
            "first_open_step_median": float(np.median(fo)) if fo else None, "first_open_from_alpha": len(fo),
            "gated_ep_lt_300": sum(r["ep"] < 300 for r in gated), "nominal_ep_lt_300": sum(r["ep"] < 300 for r in nom)}


if __name__ == "__main__":
    out = {"source": "results/train/sac_s*.log.jsonl (fault, gated, buffer) and s*/phase_train/ep*_alpha.npy",
           **{f"s{s}": seed(s) for s in (1, 2, 3)}}
    (P / "reports/train_nominal_gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
