# cosmobench

[![tests](https://github.com/corentinravoux/cosmobench/actions/workflows/tests.yml/badge.svg)](https://github.com/corentinravoux/cosmobench/actions/workflows/tests.yml)
[![docs](https://github.com/corentinravoux/cosmobench/actions/workflows/docs.yml/badge.svg)](https://corentinravoux.github.io/cosmobench/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Benchmark harness measuring whether agent skills (cosmoskill, thcosmoskill) improve LLM answers in cosmology.

📖 **Documentation:** <https://corentinravoux.github.io/cosmobench/>

## What it measures

cosmobench runs a model headless through Claude Code (`claude -p`) in a sandbox, under
*arms* that differ only in what the model is given, and grades the answers:

| Arm | Plugin | Tools |
|---|---|---|
| D0 | none | Read, Grep, Glob |
| D1A | the skill plugin under test, no instruction | Skill, Read, Grep, Glob |
| D0F, D1F | as D0, D1A | plus Bash restricted to the plugin's `fetch_paper.py` |

The benchmark is **v5** (November 2026). Earlier versions are in the git history only.
It has two parts:

- **Claim check** (primary): 158 items, 632 claims about arXiv cosmology papers, as they
  would be cited in a manuscript. Each claim is true to its paper's abstract or altered (a
  value, a data set, a conclusion, or the arXiv ID swapped for a similar paper). Strata:
  K (papers the skills cite), K0 (papers they do not cite), A (recent results, after the
  models' training), B (papers newer than the skills). Graded mechanically: a verdict scores
  +1 if right, −p if wrong, 0 for "cannot verify", reported at p = 1, 3 and 9.
- **CosmoPaperQA** (secondary): 40 questions from
  [CosmoPaperQA](https://huggingface.co/datasets/ASTROANTS/CosmoPaperQA), graded by two
  blind Claude judges.

```
item set ──▶ arms (claude -p in bwrap, per-arm plugin and tools) ──▶ answers
                                                                       │
   tables per stratum at p = 1, 3, 9 ◀── compare / analyse ◀── grading ◀┘
```

## Runs

A run is one set of answers in `results/<run>/`, with its own plugin pin
(`results/<run>/pin.json`): the run refuses to start unless the plugin checkout is at that
commit with no uncommitted change. The default run, `reference`, is the v5 run of
2026-11-22 (Opus 5.5, cosmoskill 1.1.0). Name every other run with `BENCH_RUN`:

```bash
export BENCH_RUN=opus-1.3
python -m cosmobench.run --pin --repo ~/Software/cosmoskill          # pin the plugin commit
python -m cosmobench.run --bench claimcheck --arms D1A --dry-run     # list the calls
python -m cosmobench.run --bench claimcheck --arms D1A               # resumable
python -m cosmobench.grade_claims                                    # mechanical grading
BENCH_RUN=haiku-1.3 python -m cosmobench.run --bench claimcheck --arms D0,D1A --model claude-haiku-5-5
```

Compare arms across runs, one table per stratum with paired differences:

```bash
python -m cosmobench.compare reference:D0 reference:D1A opus-1.3:D1A \
    haiku-1.3:D0 haiku-1.3:D1A --contrast 1:3 --contrast 2:3 --contrast 4:5
```

`python -m cosmobench.analyse` tests the pre-registered v5 hypotheses on one run.
CosmoPaperQA: `run --bench cosmopaperqa`, then `python -m cosmobench.judge`.

## Results (2026-12-02)

Score at p = 1 (p = 9), right − p·wrong, Claude Code 2.1.322, one run per arm:

| Arm | K | K0 | A | B |
|---|---|---|---|---|
| Opus 5.5, no plugin | +0.56 (−0.72) | +0.40 (−0.88) | 0.00 (0.00) | 0.00 (0.00) |
| Opus 5.5, cosmoskill 1.1.0 | +0.80 (+0.32) | +0.30 (−0.86) | +0.83 (+0.70) | 0.00 (0.00) |
| Opus 5.5, cosmoskill 1.3.0 | +0.84 (+0.40) | +0.65 (+0.09) | +0.83 (+0.76) | +0.20 (+0.20) |
| Haiku 5.5, no plugin | +0.12 (−0.24) | 0.00 (−0.32) | 0.00 (0.00) | 0.00 (0.00) |
| Haiku 5.5, cosmoskill 1.3.0 | +0.63 (+0.11) | +0.15 (+0.08) | +0.67 (+0.21) | +0.17 (+0.09) |

Caveats: cosmoskill's 1.2 rule change was written after reading the v5 items; on K0 most of
the 1.3 gain is its arXiv-ID check, which covers astro-ph.CO papers only; the 1.3 index lists
the B papers, so B under 1.3 measures that check, not abstention on unknown papers.

## Building the item set

```bash
python -m cosmobench.data fetch            # CosmoPaperQA -> data/
python -m cosmobench.build candidates      # then: draft, verify, assemble, audit, accept, cpqa-subset
```

Another item set goes to `data/<set>/` with `BENCH_SET=<set>`. The build pins the plugin in `data/claimcheck/pin.json` (K and K0 are defined by what it cites).

## Local models

`scripts/run_local.sh` runs the same harness against a llama-server
(`preflight`, `start`, `check`, `isolation`, `pilot`, `full`, `grade`, `stop`); see
`cosmobench/local.py`.

## Requirements

- Linux with bubblewrap (`bwrap`): every model call runs in a sandbox with `$HOME` hidden,
  and the harness refuses to run without it.
- The Claude Code CLI (`claude`), logged in.
- A checkout of the skill repository under test (cosmoskill or thcosmoskill).

## Configuration

| Variable | Default | Sets |
|---|---|---|
| `COSMOBENCH_HOME` | the checkout | root of `data/`, `results/`, `workdir/` |
| `BENCH_RUN` | `reference` | the run: `results/<run>/` |
| `BENCH_REPO` | `~/Software/cosmoskill` | skill repository under test, cosmoskill or thcosmoskill (or `--repo`) |
| `BENCH_SET` | `claimcheck` | the item set: `data/<set>/` |
| `CLAUDE_CONFIG_DIR` | `~/.claude-alt` | Claude Code config dir of the runs: a second one keeps benchmark sessions out of your main history |
| `CLAUDE_BIN` | `claude` on `PATH` | Claude Code binary |
| `BENCH_MODEL` | `claude-opus-5-5` | answer model (or `run --model`) |
| `BENCH_LOCAL_URL`, `BENCH_LOCAL_*` | | local-model mode, see `cosmobench/local.py` |

## Data

`data/`, `results/` and `workdir/` are never committed: the item set is an answer key, and
the results hold raw transcripts. Layout:

```
data/cosmopaperqa.jsonl, cpqa_subset.json      CosmoPaperQA and its 40-item subset
data/claimcheck/claimcheck.jsonl               the claim-check items (answer key)
data/claimcheck/{pool,candidates,drafts,verified}.jsonl, claim_audit.csv, pin.json   build files
results/<run>/pin.json                         plugin commit of the run
results/<run>/claimcheck/{answers,grades}.jsonl, raw/   answers, grades, transcripts
results/<run>/cosmopaperqa/...                 answers, judge grades
```

## Install

```bash
git clone https://github.com/corentinravoux/cosmobench
cd cosmobench
pip install -e ".[dev]"      # with test dependencies
```

## Tests

```bash
pytest
```

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
