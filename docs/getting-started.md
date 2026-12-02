# Getting started

## Install

```bash
git clone https://github.com/corentinravoux/cosmobench
cd cosmobench
pip install -e ".[dev]"
```

Linux with bubblewrap (`bwrap`) and a logged-in Claude Code CLI are required: every model
call runs in a sandbox with `$HOME` hidden.

## A first run

The claim-check item set (`data/claimcheck/claimcheck.jsonl`) is an answer key and is not
distributed; build it with `python -m cosmobench.build` or obtain it from the maintainer.

```bash
python -m cosmobench.data fetch                                   # CosmoPaperQA -> data/
export BENCH_RUN=my-run
python -m cosmobench.run --pin --repo ~/Software/cosmoskill       # pin the plugin commit of this run
python -m cosmobench.check_isolation ~/Software/cosmoskill        # any FAIL stops the benchmark
python -m cosmobench.run --bench claimcheck --arms D0,D1A --dry-run
```

Drop `--dry-run` to make the calls; answers go to `results/my-run/`, outside git. Then:

```bash
python -m cosmobench.grade_claims
python -m cosmobench.compare my-run:D0 my-run:D1A
```
