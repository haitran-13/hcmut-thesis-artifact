#!/usr/bin/env python3
"""q_nom.npy (registration 3.3) = q_ref of the checkpoint read by scripts/v8_rules.py (load_detector)."""
from pathlib import Path

import numpy as np
import torch

P = Path(__file__).resolve().parents[1]
CKPT = P / "models/anfis/anfis_v6ens_c4_mean.pt"
q = np.asarray(torch.load(CKPT, map_location="cpu", weights_only=False)["q_ref"], float)
assert q.shape == (65, 6) and np.isfinite(q).all(), q.shape
np.save(P / "q_nom.npy", q)
print(q.shape, CKPT)
