"""Compare claim-check arms across runs: one table per stratum, scored at every penalty.

    python3 -m cosmobench.compare reference:D0 reference:D1A opus-1.3:D1A
    python3 -m cosmobench.compare reference:D0 reference:D1A opus-1.3:D1A haiku-1.3:D0 haiku-1.3:D1A \\
        --contrast 1:3 --contrast 2:3 --contrast 4:5 --out results/comparison.md

Each spec is `<run>:<arm>`, read from results/<run>/claimcheck/grades.jsonl (written by
`BENCH_RUN=<run> python3 -m cosmobench.grade_claims`). A claim scores +1 if right, −p if wrong
(false confirm or false alarm), 0 if the answer cannot verify it; claims the audit excluded are
left out. Each table gives right, abstain and wrong rates and the score at p = 1, 3 and 9.
`--contrast i:j` (1-based) adds the paired difference spec j − spec i on the claims both
answered, with the 95 % interval of cosmobench.analyse (blocks of items, t interval);
without it, every spec is compared with the first. `--without attribution` leaves a claim type out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analyse import PENALTIES, contrast, in_, is_error
from .common import ROOT, read_jsonl

STRATA = ("K", "K0", "A", "B")


def load(spec: str, results: Path) -> list[dict]:
    run, _, arm = spec.partition(":")
    path = results / run / "claimcheck" / "grades.jsonl"
    rows = [dict(g, arm=spec) for g in read_jsonl(path) if g["arm"] == arm and not g.get("excluded")]
    if not rows:
        raise SystemExit(f"no graded claims for arm {arm} in {path}")
    return rows


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    right = sum(r["outcome"] == "right" for r in rows) / n
    error = sum(is_error(r) for r in rows) / n
    return {"n": n, "right": right, "abstain": 1 - right - error, "error": error,
            **{f"p{p}": right - p * error for p in PENALTIES}}


def report(specs: list[str], pairs: list[tuple[int, int]], results: Path, without: tuple = ()) -> str:
    rows = [r for s in specs for r in load(s, results) if r.get("type") not in without]
    out = [f"Claim check, scored right − p·wrong (abstain 0). Runs: {', '.join(specs)}."
           + (f" Without {', '.join(without)} claims." if without else ""), ""]
    for stratum in STRATA:
        sub = [r for r in rows if r["stratum"] == stratum]
        if not sub:
            continue
        out += [f"## {stratum}", "", "| arm | claims | right | abstain | wrong | "
                + " | ".join(f"p = {p}" for p in PENALTIES) + " |",
                "|---|---|---|---|---|" + "---|" * len(PENALTIES)]
        present = [s for s in specs if any(r["arm"] == s for r in sub)]  # the paper-reading arms skip some strata
        for s in present:
            m = summary([r for r in sub if r["arm"] == s])
            out.append(f"| {s} | {m['n']} | {m['right']:.2f} | {m['abstain']:.2f} | {m['error']:.2f} | "
                       + " | ".join(f"{m[f'p{p}']:+.2f}" for p in PENALTIES) + " |")
        out.append("")
        for i, j in pairs:
            a, b = specs[i - 1], specs[j - 1]
            if a not in present or b not in present:
                continue
            cells = []
            for p in PENALTIES:
                c = contrast(rows, a, b, f"p{p}", in_(stratum))
                cells.append(f"{c['diff']:+.2f} [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}]")
            out.append(f"- {b} − {a}: " + " / ".join(cells) + f" (p = {', '.join(map(str, PENALTIES))})")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+", help="<run>:<arm>, e.g. reference:D0")
    ap.add_argument("--contrast", action="append", default=[], help="i:j, 1-based: spec j − spec i")
    ap.add_argument("--without", action="append", default=[], help="claim type to leave out, e.g. attribution")
    ap.add_argument("--out", type=Path, help="also write the tables to this file")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    a = ap.parse_args(argv)
    pairs = [tuple(int(x) for x in c.split(":")) for c in a.contrast] or [(1, k) for k in range(2, len(a.specs) + 1)]
    text = report(a.specs, pairs, a.results, tuple(a.without))
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
