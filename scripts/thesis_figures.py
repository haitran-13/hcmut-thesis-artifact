#!/usr/bin/env python3
"""Chapter 6 figures from reports/ only: reports/thesis_numbers.json (N4 Wilson intervals) and reports/throughput_test_b.json (tp).

Usage: python3 scripts/thesis_figures.py [--copy-to DIR]     writes reports/figures/ch6_*.png, optionally copies them (and
                                                            reports/figures/train_return.png) to DIR
       python3 scripts/thesis_figures.py selftest
Palette: categorical slots 1-7 of the dataviz reference palette (validator: all checks pass on the light surface); each mode also
has its own hatch, so the bars stay apart in black and white. Bars carry their value, so a bar at or near 0 is still readable.
"""
import json
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from score_f import DEV_BRANCHES, P  # noqa: E402
from thesis_numbers import MODE_NAMES, REC  # noqa: E402

COLORS = dict(zip(DEV_BRANCHES, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")))
HATCHES = dict(zip(DEV_BRANCHES, ("", "////", "\\\\\\\\", "xxxx", "....", "----", "++++")))
FAULT_NAMES = {"nominal": "Nominal", "weak": "Weak joint", "jerky": "Jerky", "pause": "Pause", "vibration": "Vibration"}


def series(get, faults):
    """Values per mode; a missing value (None or absent key) is skipped with a warning and drawn as no bar."""
    out = {}
    for m in DEV_BRANCHES:
        vals = []
        for f in faults:
            try:
                v = get(m, f)
            except (KeyError, TypeError):
                v = None
            if v is None:
                warnings.warn(f"no value for {m}/{f}, bar skipped")
            vals.append(v)
        out[m] = vals
    return out


def wilson_err(cell: dict) -> tuple:
    """Lower and upper error-bar lengths, clamped to >= 0 (a Wilson bound can sit a rounding step beyond the rate)."""
    return max(0.0, cell["rate"] - cell["lo"]), max(0.0, cell["hi"] - cell["rate"])


def bars(ax, faults, vals: dict, errs: dict | None = None):
    w = 0.8 / len(DEV_BRANCHES)
    x = np.arange(len(faults))
    for i, m in enumerate(DEV_BRANCHES):
        xs = x + (i - (len(DEV_BRANCHES) - 1) / 2) * w
        for j, v in enumerate(vals[m]):
            if v is None:
                continue
            e = None if errs is None or errs[m][j] is None else np.array(errs[m][j]).reshape(2, 1)
            ax.bar(xs[j], v, w * 0.92, color=COLORS[m], hatch=HATCHES[m], edgecolor="#2b2b29", linewidth=0.3, yerr=e, capsize=1.2,
                   error_kw={"elinewidth": 0.5, "ecolor": "#52514e"}, label=MODE_NAMES[m] if j == 0 else None)
            top = v + (e[1, 0] if e is not None else 0)
            ax.text(xs[j], top + 0.02, f"{v:.3f}", rotation=90, ha="center", va="bottom", fontsize=4.5, color="#0b0b0b")
    ax.set_xticks(x, [FAULT_NAMES[f] for f in faults])
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)


def draw(rep: Path, out: Path) -> list:
    n4 = json.loads((rep / "thesis_numbers.json").read_text())["N4"]["test_b"]["cells"]
    tp = json.loads((rep / "throughput_test_b.json").read_text())["tp"]
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["hatch.linewidth"] = 0.7
    written = []

    fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    for ax, k, lab in zip(axs, ("rsr", "rsr_on_time"), ("RSR", "On-time RSR")):
        vals = series(lambda m, f: n4[f"{m}/{f}"][k]["rate"], REC)
        errs = series(lambda m, f: wilson_err(n4[f"{m}/{f}"][k]), REC)
        bars(ax, REC, vals, errs)
        ax.set_ylabel(lab)
    axs[0].legend(ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(p := out / "ch6_rsr_block_b.png", dpi=300)
    plt.close(fig)
    written.append(p)

    fig, axs = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    faults = ("nominal",) + REC
    for ax, k, lab in zip(axs, ("rel_0", "rel_30"), ("Relative throughput, $R$ = 0 s", "Relative throughput, $R$ = 30 s")):
        bars(ax, faults, series(lambda m, f: tp[f"{m}/{f}"][k], faults))
        ax.set_ylabel(lab)
    axs[0].legend(ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(p := out / "ch6_throughput_block_b.png", dpi=300)
    plt.close(fig)
    written.append(p)
    return written


def selftest() -> None:
    lo, hi = wilson_err({"rate": 1.0, "lo": 0.91, "hi": 1.0000000000000002})
    assert abs(lo - 0.09) < 1e-12 and 0 <= hi < 1e-12
    assert min(wilson_err({"rate": 0.5, "lo": 0.5000001, "hi": 0.4999})) == 0.0  # clamped, never negative
    with tempfile.TemporaryDirectory() as t, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rep = Path(t)
        cell = {"rate": 0.5, "lo": 0.4, "hi": 0.6}
        cells = {f"{m}/{f}": {"rsr": cell, "rsr_on_time": cell} for m in DEV_BRANCHES for f in REC}
        cells["c/weak"] = {"rsr": cell, "rsr_on_time": None}  # a None cell must be skipped, not crash
        (rep / "thesis_numbers.json").write_text(json.dumps({"N4": {"test_b": {"cells": cells}}}))
        tp = {f"{m}/{f}": {"rel_0": 0.0, "rel_30": 0.0} for m in DEV_BRANCHES for f in ("nominal",) + REC}
        (rep / "throughput_test_b.json").write_text(json.dumps({"tp": tp}))
        got = draw(rep, rep / "fig")
        assert all(p.exists() for p in got) and len(got) == 2
        assert any("c/weak" in str(x.message) for x in w), "missing value not reported"
        vals = series(lambda m, f: cells[f"{m}/{f}"]["rsr"]["rate"], REC)
        assert vals["on_s1"] == [0.5] * 4
    print("thesis_figures selftest OK (keys read, error bars >= 0, None skipped with a warning)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
        sys.exit(0)
    files = draw(P / "reports", P / "reports/figures")
    if "--copy-to" in sys.argv:
        dst = Path(sys.argv[sys.argv.index("--copy-to") + 1])
        for f in files + [P / "reports/figures/train_return.png"]:
            shutil.copy2(f, dst / f.name)
    print("wrote " + ", ".join(str(f.relative_to(P)) for f in files))
