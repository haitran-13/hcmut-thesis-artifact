#!/usr/bin/env python3
"""C1 (review check): replay of SAC training seed 3 with camera images (results/img/c1_train_s3, run_img.sh c1).

  c1_scene.py   writes reports/c1_scene.json

Frame-0 embedding distance per episode, as train_nominal_gate_cause.py (reference: mean frame-0 embedding of the first
40 episodes of the original run results/train/s3; a rise > 5 between consecutive episodes marks a shift), for the
original run and the replay; the episode before the shift (fault, TRANSIT timeout) in both; the frame-0 images
img/ep<k>_f0000.png before and after the shift of the replay are the evidence of what changed in the scene.
"""
import json

import numpy as np

from score_f import P
from train_nominal_gate_cause import e0

ORIG, REP = P / "results/train/s3", P / "results/img/c1_train_s3"


def shift(dist: dict):
    eps = sorted(dist)
    return next((e for a, e in zip(eps, eps[1:]) if dist[e] - dist[a] > 5), None)


def side(run, log, dist) -> dict:
    s = shift(dist)
    R = {r["ep"]: r for r in map(json.loads, log.read_text().splitlines())}
    out = {"episodes": len(dist), "shift_episode": s, "frame0_dist_median_first40": round(float(np.median([dist[e] for e in range(40) if e in dist])), 1)}
    if s is not None:
        before, after = [dist[e] for e in dist if e < s], [dist[e] for e in dist if e >= s]
        out.update({"shift_after_episode": s - 1, "shift_after_fault": R[s - 1]["fault"], "shift_after_episode_reached_goal": R[s - 1]["reached"],
                    "frame0_dist_median_before": round(float(np.median(before)), 1), "frame0_dist_median_after": round(float(np.median(after)), 1),
                    "frame0_dist_min_after": round(float(min(after)), 1), "episodes_after": len(after)})
    return out


if __name__ == "__main__":
    O, N = e0(ORIG / "phase_train"), e0(REP / "phase_train")
    ref = np.mean([O[e] for e in range(40)], 0)
    dO = {e: float(np.linalg.norm(v - ref)) for e, v in O.items()}
    dN = {e: float(np.linalg.norm(v - ref)) for e, v in N.items()}
    ro = side(ORIG, P / "results/train/sac_s3.log.jsonl", {e: dO[e] for e in dN})
    rn = side(REP, REP / "sac_s3_replay.log.jsonl", dN)
    logO = [json.loads(l) for l in (P / "results/train/sac_s3.log.jsonl").read_text().splitlines()]
    logN = [json.loads(l) for l in (REP / "sac_s3_replay.log.jsonl").read_text().splitlines()]
    same = sum(a["fault"] == b["fault"] and a["fp"] == b["fp"] for a, b in zip(logO, logN))
    res = {"source": "results/train/s3 (original), results/img/c1_train_s3 (replay, run_img.sh c1)",
           "replay": {"episodes": len(logN), "same_fault_and_parameter_as_original": same,
                      "same_reached_as_original": sum(a["reached"] == b["reached"] for a, b in zip(logO, logN))},
           "original_first_episodes": ro, "replay_scene": rn,
           "images": {"before": f"img/ep{rn['shift_episode'] - 1:04d}_f0000.png", "after": f"img/ep{rn['shift_episode']:04d}_f0000.png"} if rn["shift_episode"] else None}
    (P / "reports/c1_scene.json").write_text(json.dumps(res, indent=1))
    if rn["shift_episode"]:  # figure: frame 0 before and after the shift, crop C4 in magenta
        import cv2
        ims = [cv2.imread(str(REP / res["images"][k])) for k in ("before", "after")]
        for im in ims:
            cv2.rectangle(im, (109, 80), (549, 520), (255, 0, 255), 2)
        cv2.imwrite(str(P / "reports/figures/train_scene_shift.png"), np.hstack([ims[0], np.full((ims[0].shape[0], 12, 3), 255, np.uint8), ims[1]]))
    print(json.dumps(res, indent=1))
