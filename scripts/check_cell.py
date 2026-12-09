#!/usr/bin/env python3
"""Checks after one Webots cell (PREREG_c4 section 8, as scripts/test_check_c4.py of the rerun). Exit 1 on any failure.

  check_cell.py <cell_dir> <n_episodes_run> <mode_line|-> [weak]
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

d, n_run, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
log = (d / "anomaly_run.log").read_text(errors="replace")
txt = (d / "outcomes.jsonl").read_text() if (d / "outcomes.jsonl").is_file() else ""
rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
nan_alpha = sum(int((~np.isfinite(np.load(p))).sum()) for p in (d / "phase_train").glob("ep*_alpha.npy"))
invalid = sum(str(r.get("note", "")).startswith("INVALID_SUPPLY") for r in rows if r["episode"] > 0)
ok = {"episodes": sorted(r["episode"] for r in rows) == list(range(n_run)),
      "crop": "crop box=(109, 80, 549, 520)" in log,
      "providers": sorted(set(re.findall(r"providers=\[[^\]]*\]", log))) == ["providers=['CPUExecutionProvider']"],
      "traceback": "Traceback" not in log,
      "nan": "NaN" not in txt and nan_alpha == 0
             and not any(isinstance(v, float) and not math.isfinite(v) for r in rows for v in r.values()),
      "invalid": invalid <= (max(n_run - 1, 1) // 10 or 1),
      "alpha_files": len(list((d / "phase_train").glob("ep*_alpha.npy"))) >= len(rows),
      "mode_line": mode == "-" or mode in log}
if len(sys.argv) > 4:
    ok["weak_line"] = "weak joints=(0, 1) P=" in log
fails = [k for k, v in ok.items() if not v]
print(json.dumps({"cell": str(d), "episodes": len(rows), "invalid": invalid, "fails": fails}))
sys.exit(1 if fails else 0)
