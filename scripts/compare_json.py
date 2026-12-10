#!/usr/bin/env python3
"""Compare a rescored JSON with the committed one: compare_json.py <new> <reference>. Exit 1 on any difference outside EXPECTED.

EXPECTED lists the fields that cannot match by construction (README, section Expected differences):
wall-clock timings of the SAC actor and the host that timed them (N1b reproduction_host), a note added by a later subcommand,
fields added to the scorer after a phase was scored, and the absolute checkpoint path recorded by anfis_rules. Floats equal to 1e-9 (relative) count as equal.
"""
import json
import sys

EXPECTED = ("/N1b/per_seed", "/N1b/reproduction_host", "/N11/actor_", "/N12/note", "/checkpoint")
ADDED_LATER = ("placed", "jd8_mean", "timeouts", "fuzzy_coverage")


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in b and k in ADDED_LATER:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'new' if k in a else 'reference'}")
            else:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float) and abs(a - b) <= 1e-9 * max(1.0, abs(b)):
        return
    elif a != b:
        out.append(f"{path}: new={str(a)[:100]} reference={str(b)[:100]}")


def main():
    try:
        new, ref = (json.load(open(p)) for p in sys.argv[1:3])
    except FileNotFoundError as e:
        print(f"  MISSING {e.filename}")
        return 1
    d = []
    walk(new, ref, "", d)
    real = [x for x in d if not x.startswith(EXPECTED)]
    print(f"  {'MATCH' if not real else 'DIFF'} {sys.argv[1]}" + (f" ({len(d) - len(real)} expected differences)" if len(d) > len(real) else "")
          + "".join(f"\n    {x}" for x in real[:10]) + (f"\n    ... {len(real)} differences" if len(real) > 10 else ""))
    return 1 if real else 0


if __name__ == "__main__":
    sys.exit(main())
