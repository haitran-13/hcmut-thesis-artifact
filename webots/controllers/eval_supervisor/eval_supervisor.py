#!/usr/bin/env python3
"""Lightweight Webots supervisor for the 45-degree camera evaluation.

Monitors the shared episode counter at /tmp/cam45_episode.txt and quits the
simulation once the controller signals completion (episode == -1). Episode
scheduling and fault injection are handled by the conveyor_supervisor and
eval_ctrl_anomaly controllers; this supervisor only watches for run completion.
"""

from __future__ import annotations

import os
from controller import Supervisor

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())
AUTO_QUIT = os.environ.get("CAM45_AUTO_QUIT", "1") != "0"
EPISODE_FILE = "/tmp/cam45_episode.txt"


def _read_episode() -> int | None:
    try:
        with open(EPISODE_FILE, "r", encoding="utf-8") as file:
            return int(file.read().strip())
    except Exception:
        return None

print("[Cam45-Sup] Supervisor active; waiting for episode-completion signal", flush=True)

while robot.step(timestep) != -1:
    if not AUTO_QUIT:
        continue
    episode = _read_episode()
    if episode == -1:
        print("[Cam45-Sup] all nominal episodes complete -> simulationQuit(0)", flush=True)
        robot.simulationQuit(0)
        break
