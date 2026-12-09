#!/usr/bin/env python3
"""Appendix A10 (C5) of the preregistration: block B scoring (score_f.score_test_b, paired.compute, throughput.run and the
block B numbers of thesis_numbers.py) on another block of results, no new definition.

  score_c5.py [test_c]  checks sha256_base.txt and sha256_c5.txt, then writes reports/test_c.json, paired_test_c.json, throughput_test_c.json,
                        thesis_numbers_test_c.json and reports/<today>_test_c.md; exit 1 when "valid" is false or "tool_error" is not empty.
                        An exception of throughput or paired, or of the thesis_numbers functions, or a mismatch of the thesis_numbers check
                        (block B part, against the scores in memory), goes to "tool_error" ("valid" and "halt" of score_test_b unchanged) and
                        the files of that step and after are not written. Stops, nothing written, when results/test_c is not its own folder,
                        or when an output already exists, unless C5_RESCORE=1 (old outputs moved to reports/old/<name>.<time>)
  score_c5.py selftest  the same path on results/test_b must give reports/test_b.json, paired.json and throughput_test_b.json byte for byte,
                        and the block B numbers of reports/thesis_numbers.json number for number
The block B scorers read <root>/test_b: <root> is a temporary directory where test_b links to results/<block> and test_a to results/test_a (N1).
Keys named test_b in thesis_numbers_<block>.json are those scorer names; the data are from results/<block>.
"""
import datetime
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

import paired
import thesis_numbers as tn
import throughput
from score_f import DEV_BRANCHES, DEV_FAULTS, P, score_test_b

NAMES = ("N2", "N4", "N5", "N6", "N7", "N8", "N10", "N12")
DROP = ("test_a", "both_blocks", "note", "actor_p50_ms", "actor_max_ms")
dump = lambda d: json.dumps(d, indent=1)


def score(block: str) -> dict:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "test_b").symlink_to(P / "results" / block)
        (root / "test_a").symlink_to(P / "results/test_a")
        q_nom = np.load(P / "q_nom.npy")
        sc = score_test_b(root, q_nom)
        out = {"score": sc, "tool_error": []}
        if sc["policies"] is None:
            return out
        (root / "test_b.json").write_text(dump(sc))
        try:
            out["throughput"] = throughput.run("test_b", root)
            out["paired"] = paired.compute(P / "results" / block)
        except Exception as e:
            out.pop("throughput", None)
            return fail(out, f"throughput or paired: {type(e).__name__}: {e}")
        (root / "throughput_test_b.json").write_text(dump(out["throughput"]))
        try:
            blocks = {"test_b": tn.Block(root, "test_b", q_nom)}
            N = {"N1": tn.n1(root)} | {k: getattr(tn, k.lower())(blocks) for k in NAMES}
            N = {k: {x: y for x, y in v.items() if x not in DROP} for k, v in N.items()}
            N1b = json.loads((P / "reports/thesis_numbers.json").read_text())["N1b"]
            N["N11"] = {k: v for k, v in tn.n11({"N1b": N1b, "N4": N["N4"], "N6": N["N6"], "N7": N["N7"]}, sc).items() if k not in DROP}
            bad = tn.check(blocks, N, root)
        except Exception as e:
            return fail(out, f"thesis_numbers: {type(e).__name__}: {e}")
        if bad:
            return fail(out, f"thesis_numbers check mismatch: {bad}")
        out["numbers"] = {"block": block, "source": f"results/{block}", **N}
    return out


def fail(out: dict, why: str) -> dict:
    print(f"ERROR: {why}", file=sys.stderr)
    out["tool_error"].append(why)
    return out


def own_folder(results: Path, what: str):
    try:
        R = (results / what).resolve()
    except (OSError, RuntimeError) as e:
        return f"results/{what} cannot be resolved ({e})"
    if R != results.resolve() / what:
        return f"results/{what} resolves to {R}"
    same, broken = [], []
    for d in sorted(results.iterdir()):
        try:
            if d.name != what and d.resolve() == R:
                same.append(d.name)
        except (OSError, RuntimeError):
            broken.append(d.name)
    why = ([f"results/{what} is the same directory as {same}"] if same else []) + ([f"cannot resolve {broken} in results/"] if broken else [])
    return "; ".join(why) or None


def old_outputs(rep: Path, what: str) -> list:
    names = (what, f"paired_{what}", f"throughput_{what}", f"thesis_numbers_{what}")
    return [f for f in (rep / f"{n}.json" for n in names) if f.exists()] + sorted(rep.glob(f"*_{what}.md"))


def old_targets(files: list, rep: Path) -> list:
    ts = f"{datetime.datetime.now():%Y%m%d_%H%M%S_%f}"
    pairs = [(f, rep / "old" / f"{f.name}.{ts}") for f in files]
    if any(d.exists() for _, d in pairs):
        sys.exit(f"STOP: {[d.name for _, d in pairs if d.exists()]} exist in reports/old; nothing moved or written")
    return pairs


def move_old(pairs: list, rep: Path) -> None:
    (rep / "old").mkdir(exist_ok=True)
    for f, d in pairs:
        f.rename(d)


def markdown(block: str, r: dict) -> str:
    s, n = r["score"], lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    nc = lambda x: f"{x['x1']}/{x['n1']} - {x['x2']}/{x['n2']} = {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    L = [f"# C5: block B repeated on results/{block}", ""] + ([f"**tool_error** = {r['tool_error']}", ""] if r["tool_error"] else []) + [
         "Design: appendix A10 (criteria and reading of A6.5) of the preregistration. "
         "Numbers: " + ", ".join(f"`reports/{f}{block}.json`" for k, f in (("score", ""), ("paired", "paired_"), ("throughput", "throughput_"), ("numbers", "thesis_numbers_")) if k in r)
         + f" from `python3 scripts/score_c5.py {block}`.", "", f"`valid` = {s['valid']}; `halt` = {s['halt'] or '[]'}", ""]
    if "numbers" not in r:
        L += [f"numbers not written: {'; '.join(r['tool_error']) or 'no criteria (a cell without .done or an empty E)'}", ""]
    if "paired" not in r:
        return "\n".join(L) + "\n"
    pol = s["policies"]
    L += [f"E per fault: " + ", ".join(f"{f} {v}" for f, v in s["E"].items()) + f"; |U| = {s['n_U']}", "",
          f"`criteria` = {s['criteria']}; `Q1` = {s['Q1']}; `Q2` = {s['Q2']}", "",
          "| criterion | " + " | ".join(f"`{p}`" for p in pol) + " |", "|---|" + "---|" * len(pol)]
    rows = (("1. stops on U at speed", lambda v: f"{v['1_speed']['stops_on_U']}/{v['1_speed']['n_U']}, {v['1_speed']['pass']}"),
            ("2. nominal on time, stops", lambda v: f"{v['2_nominal']['on_time']}/{v['2_nominal']['n']}, {v['2_nominal']['stops']}/{v['2_nominal']['n']}"),
            ("2. nominal acc_rms vs c", lambda v: f"{n(v['2_nominal']['acc_rms'], 2)} vs {n(v['2_nominal']['acc_rms_c'], 2)}, {v['2_nominal']['pass']}"),
            ("3. RSR on - off", lambda v: nc(v["3_vs_off"]["rsr"]["pooled"])),
            ("3. RSR on time on - off", lambda v: f"{nc(v['3_vs_off']['rsr_on_time']['pooled'])}, {v['3_vs_off']['pass']}"),
            ("4. jd8 weak on vs gq90, Wilcoxon p", lambda v: f"{n(v['4_vs_gq90']['jd8_on'], 4)} vs {n(v['4_vs_gq90']['jd8_gq90'], 4)}, p {n(v['4_vs_gq90']['wilcoxon_p'], 4)}"),
            ("4. RSR on time on - gq90", lambda v: f"{nc(v['4_vs_gq90']['rsr_on_time'])}, {v['4_vs_gq90']['pass']}"))
    L += [f"| {lab} | " + " | ".join(fn(v) for v in pol.values()) + " |" for lab, fn in rows]
    tp = r["throughput"]["tp"]
    L += ["", "| cell | n | placed | on time | stops | timeouts | jd8 median | acc_rms | Fuzzy Coverage (%) | knocked | TP_0 rel |", "|---|" + "---|" * 10]
    L += [f"| `{k}` | {c['n']} | {c['placed']} | {c['on_time']} | {c['stops']} | {c['timeouts']} | {n(c['jd8_median'], 4)} | {n(c['acc_rms'], 1)} | "
          f"{n(c['fuzzy_coverage'], 1)} | {c['knocked']} | {n(tp[k]['rel_0'])} |" for k, c in s["cells"].items()]
    L += ["", "Paired sensitivity (paired.py): pooled difference [bootstrap 95 %], recoverable faults", "", "| comparison | difference |", "|---|---|"]
    L += [f"| `{k}` | {v['pooled']['diff']:+.3f} [{v['pooled']['lo']:+.3f}, {v['pooled']['hi']:+.3f}] |" for k, v in r["paired"]["comparisons"].items()]
    return "\n".join(L) + "\n"


def selftest() -> None:
    r = score("test_b")
    rep = P / "reports"
    for got, name in ((r["score"], "test_b.json"), (r["throughput"], "throughput_test_b.json"), (r["paired"], "paired.json")):
        assert dump(got) == (rep / name).read_text(), f"{name} differs"
    saved = json.loads((rep / "thesis_numbers.json").read_text())
    for k in ("N1",) + NAMES + ("N11",):
        want = {x: y for x, y in saved[k].items() if x not in DROP}
        assert json.loads(dump(r["numbers"][k])) == want, f"{k} differs"
    assert r["tool_error"] == [] and "thesis_numbers_test_b.json" in markdown("test_b", r)
    boom = lambda *a: (_ for _ in ()).throw(KeyError("boom"))
    for mod, name, why, gone in ((paired, "compute", "throughput or paired: KeyError: 'boom'", ("throughput", "paired", "numbers")),
                                 (tn, "check", "thesis_numbers: KeyError: 'boom'", ("numbers",)),
                                 (tn, "check", "thesis_numbers check mismatch: ['x']", ("numbers",))):
        keep = getattr(mod, name)
        setattr(mod, name, boom if "mismatch" not in why else lambda *a: ["x"])
        try:
            e = score("test_b")
        finally:
            setattr(mod, name, keep)
        md = markdown("test_b", e)
        assert e["tool_error"] == [why] and dump(e["score"]) == dump(r["score"]) and not set(gone) & set(e), (e["tool_error"], set(e))
        assert md.startswith(f"# C5: block B repeated on results/test_b\n\n**tool_error** = {[why]}") and f"numbers not written: {why}" in md
        assert "thesis_numbers_test_b.json" not in md and (("paired_test_b.json" in md) == ("paired" in e)), md[:600]
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "test_b").symlink_to(P / "results/test_b")
        blocks = {"test_b": tn.Block(root, "test_b", np.load(P / "q_nom.npy"))}
        js = json.loads(dump(r["score"]))
        N = json.loads(dump(r["numbers"]))
        js["policies"]["on_s1"]["4_vs_gq90"].update(weak_pairs=0, jd8_on=None, jd8_gq90=None)
        js["policies"]["on_s1"]["2_nominal"].update(pairs_acc=0, acc_rms=None, acc_rms_c=None)
        N["N6"]["test_b"]["on_s1/gq90"]["weak"].update(pairs=0, jd8=None)
        N["N6"]["test_b"]["on_s1/c"]["nominal"].update(pairs=0, acc_rms=None)
        (root / "test_b.json").write_text(dump(js))
        (root / "throughput_test_b.json").write_text(dump(r["throughput"]))
        assert tn.check(blocks, N, root) == []
        js["policies"]["on_s1"]["4_vs_gq90"].update(jd8_on=0.1, jd8_gq90=0.1)
        (root / "test_b.json").write_text(dump(js))
        assert tn.check(blocks, N, root) == ["test_b jd8 weak on_s1/gq90"]
        res = root / "results"
        (res / "test_b").mkdir(parents=True)
        assert own_folder(res, "test_c") is None
        (res / "test_c").symlink_to("test_b")
        assert own_folder(res, "test_c") == f"results/test_c resolves to {(res / 'test_b').resolve()}"
        (res / "test_c").unlink()
        (res / "test_c").mkdir()
        (res / "other").symlink_to("test_c")
        assert own_folder(res, "test_c") == "results/test_c is the same directory as ['other']"
        (res / "other").unlink()
        (res / "loop").symlink_to("loop")
        assert own_folder(res, "test_c") == "cannot resolve ['loop'] in results/", own_folder(res, "test_c")
    with tempfile.TemporaryDirectory() as t:
        rep = Path(t)
        for n in ("test_c.json", "thesis_numbers_test_c.json", "2026-12-06_test_c.md", "test_b.json"):
            (rep / n).write_text(n)
        old = old_outputs(rep, "test_c")
        assert [f.name for f in old] == ["test_c.json", "thesis_numbers_test_c.json", "2026-12-06_test_c.md"], old
        move_old(old_targets(old, rep), rep)
        assert old_outputs(rep, "test_c") == [] and (rep / "test_b.json").exists() and len(list((rep / "old").iterdir())) == 3
        (rep / "test_c.json").write_text("again")
        g, keep = globals(), datetime
        g["datetime"] = types.SimpleNamespace(datetime=types.SimpleNamespace(now=lambda: keep.datetime(2026, 1, 1)))
        try:
            old_targets(old_outputs(rep, "test_c"), rep)[0][1].write_text("taken")
            try:
                old_targets(old_outputs(rep, "test_c"), rep)
                raise AssertionError("collision not stopped")
            except SystemExit:
                pass
        finally:
            g["datetime"] = keep
        move_old(old_targets(old_outputs(rep, "test_c"), rep), rep)
        assert len(list((rep / "old").iterdir())) == 5 and (rep / "test_c.json").exists() is False
    assert markdown("test_b", r).count("\n| `") == len(DEV_BRANCHES) * len(DEV_FAULTS) + len(r["paired"]["comparisons"])
    print("score_c5 selftest OK (results/test_b through the new path: test_b.json, throughput_test_b.json, paired.json byte for byte; "
          f"thesis_numbers {', '.join(('N1',) + NAMES + ('N11',))} equal, block B parts; N11 without actor timing; thesis_numbers.check clean; errors of throughput/paired and of thesis_numbers (exception or mismatch) go to tool_error, valid and halt unchanged, their files not written, md starts with tool_error; check with 0 weak and 0 nominal pairs (None on both sides) clean, None on one side a mismatch; results/test_c linked to test_b, shared with another folder or next to a symlink loop refused; existing outputs found and moved to old/ twice, a taken target in old/ stops before anything moves, in a temporary folder)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "test_c"
    if what == "selftest":
        selftest()
        sys.exit(0)
    if what != "test_c" or not (P / "results" / what).is_dir():
        sys.exit(__doc__)
    why = own_folder(P / "results", what)
    if why:
        sys.exit(f"STOP: {why}; nothing written")
    for f in ("sha256_base.txt", "sha256_c5.txt"):
        if subprocess.run(["sha256sum", "-c", "--quiet", f], cwd=P).returncode:
            sys.exit(f"STOP: sha256 differs from {f}; nothing written")
    rep = P / "reports"
    old = old_outputs(rep, what)
    if old and os.environ.get("C5_RESCORE") != "1":
        sys.exit(f"STOP: {[f.name for f in old]} exist in reports/; C5_RESCORE=1 moves them to reports/old and scores again; nothing written")
    pairs = old_targets(old, rep)
    r = score(what)
    move_old(pairs, rep)
    for key, name in (("score", what), ("paired", f"paired_{what}"), ("throughput", f"throughput_{what}"), ("numbers", f"thesis_numbers_{what}")):
        if key in r:
            (rep / f"{name}.json").write_text(dump(r[key]))
    (rep / f"{datetime.date.today():%Y-%m-%d}_{what}.md").write_text(markdown(what, r))
    print(dump({k: r["score"][k] for k in ("halt", "valid", "criteria", "Q1", "Q2")}))
    print(f"tool_error = {r['tool_error']}")
    sys.exit(0 if r["score"]["valid"] and not r["tool_error"] else 1)
