#!/usr/bin/env python3
"""Proposal-weak copy of can_trace_check_v13.py: the manifest root is the cell directory (no on/ subdirectory).
v13 copy of Code/scripts/c4_can_trace_check.py (appendix A3): a can the supervisor recycles after the last
TRACE line and before READY is not followed (its TRACE position is stale, so the teleport read as a push).

Per-pick can safety check from a run logged with CAM45_CAN_TRACE=1 (conveyor supervisor TRACE lines).

For every pick (READY with the lead can on the belt, z < 0.23) the next can behind the lead is followed
from READY until the next pick:
  gap      x distance next can - lead at READY
  max_tilt largest tilt of the next can (deg); the belt stop alone gives up to ~18 deg
  dx       how far the next can moved against the belt direction (+x) while the belt was stopped
A pick is KNOCKED if the next can tilts > 30 deg or is pushed > 0.02 m; tracking stops if the supervisor
recycles that can (unseeded-style fallback teleports a queued can when the place zone is empty). Over the whole run it also counts
belt cans (not the held one) ever tilted > 30 deg, INVALID_SUPPLY, forced/deferred recycles and lost cans.
--gate: exit 1 unless every nominal run is clean (no knock, tipped, invalid supply, forced/skipped recycle,
lost can) and every fault run has no knock and no forced/skipped recycle (premature drops the can and
wrong_product hides it by design, so their lost / invalid counts are expected).
Usage: python3 Code/scripts/c4_can_trace_check.py [--gate] <manifest.tsv> [...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TRACE = re.compile(r"(\S+):([-\d.]+),([-\d.]+),([-\d.]+),(\d+)")
READY = re.compile(r"READY can=(\S+) .*pos=\(([-\d.]+),([-\d.]+),([-\d.]+)\).*lost=(\d+)")
MOVED = re.compile(r"(?:recycled|restored) (\S+) -> x=")

gate = "--gate" in sys.argv
failed = []
for man in [a for a in sys.argv[1:] if a != "--gate"]:
    for row in Path(man).read_text().splitlines()[1:]:
        scen, root = row.split("\t")
        lines = (Path(root) / "anomaly_run.log").read_text(errors="replace").splitlines()
        events = []  # ("T", {name: (x, y, z, tilt)}) or ("R", lead, z, lost)
        for line in lines:
            if "TRACE s=" in line:
                events.append(("T", {m[1]: tuple(map(float, m.groups()[1:])) for m in TRACE.finditer(line)}))
            elif (m := READY.search(line)):
                events.append(("R", m[1], float(m[4]), int(m[5])))
            elif (m := MOVED.search(line)):
                events.append(("M", m[1]))
        if not any(e[0] == "T" for e in events):
            print(f"{man} {scen}: no TRACE lines (run without CAM45_CAN_TRACE=1)")
            failed.append(scen)
            continue
        picks, last = [], {}
        belt_tipped = set()
        held = None
        moved = set()  # cans recycled since the last TRACE line
        for k, e in enumerate(events):
            if e[0] == "M":
                moved.add(e[1])
                continue
            if e[0] == "T":
                last, moved = e[1], set()
                for n, v in e[1].items():
                    if v[3] > 30 and n != held and v[2] < 0.23:
                        belt_tipped.add(n)
                continue
            _, lead, z, _ = e
            held = lead
            if z >= 0.23 or lead not in last:
                continue
            behind = {n: v for n, v in last.items() if n != lead and v[0] > last[lead][0]}
            if not behind:
                picks.append({"lead": lead, "gap": None})
                continue
            nb = min(behind, key=lambda n: behind[n][0])
            if nb in moved:
                picks.append({"lead": lead, "gap": None})
                continue  # teleported between the last TRACE and READY: position stale
            x0, tilt, dx = behind[nb][0], 0.0, 0.0
            for f in events[k + 1:]:
                if f[0] == "R" and f[2] < 0.23:
                    break  # next pick
                if f[0] == "M" and f[1] == nb:
                    break  # the supervisor teleported it (recycle fallback can take a queued can): not a push
                if f[0] == "T" and nb in f[1]:
                    tilt = max(tilt, f[1][nb][3])
                    if f[1][nb][0] > x0:
                        dx = max(dx, f[1][nb][0] - x0)
            picks.append({"lead": lead, "next": nb, "gap": round(behind[nb][0] - last[lead][0], 3),
                          "max_tilt": tilt, "dx": round(dx, 3), "knocked": tilt > 30 or dx > 0.02})
        log = "\n".join(lines)
        outc = [json.loads(x) for x in (Path(root) / "outcomes.jsonl").read_text().splitlines()]
        gaps = [p["gap"] for p in picks if p["gap"] is not None]
        r = {
            "run": f"{Path(man).parent.name}/{scen}", "episodes": sum(o["episode"] > 0 for o in outc),
            "picks_checked": len(gaps), "knocked": [p for p in picks if p.get("knocked")],
            "min_gap": min(gaps) if gaps else None,
            "max_neighbour_tilt": max((p["max_tilt"] for p in picks if p["gap"] is not None), default=None),
            "max_neighbour_dx": max((p["dx"] for p in picks if p["gap"] is not None), default=None),
            "belt_cans_tipped_ever": sorted(belt_tipped),
            "invalid_supply": sum("INVALID_SUPPLY" in (o.get("note") or "") for o in outc if o["episode"] > 0),
            "forced_recycle": log.count("recycle FORCED"), "deferred_recycle": log.count("recycle DEFERRED"),
            "recycle_skipped": log.count("recycle skipped"),
            "max_lost": max((e[3] for e in events if e[0] == "R"), default=0),
        }
        bad = r["knocked"] or r["forced_recycle"] or r["recycle_skipped"]
        if scen == "nominal":
            bad = bad or r["belt_cans_tipped_ever"] or r["invalid_supply"] or r["max_lost"]
        r["pass"] = not bad
        if bad:
            failed.append(r["run"])
        print(json.dumps(r))
if gate and failed:
    print(f"GATE FAIL: {failed}")
    sys.exit(1)
