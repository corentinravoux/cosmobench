# Changelog

## 5.0.0 — 2026-12-02

The harness of benchmark v5, the only benchmark it runs. Earlier versions (v3, the 1.1.1
re-test, TPBench) are removed and live in the git history only.

- **Runs.** A run is `results/<run>/` with its own plugin pin `pin.json`; `BENCH_RUN`
  defaults to `reference`, the v5 run of 2026-11-22. `BENCH_SET` and `BENCH_CONFIG` are
  gone, and so is the package pin file `cosmobench/config.json`.
- **Pin check.** A run refuses to start if the plugin checkout has uncommitted changes to
  tracked files, which would otherwise run under the pinned commit's name.
- **`run --model`** answers with another model (e.g. `claude-haiku-5-5`), recorded in
  every answer.
- **`cosmobench.compare`**: one table per stratum across runs and arms, scored at
  p = 1, 3, 9, with paired differences and their 95 % intervals.
- `analyse_v5` is now `analyse`, and `build_v5` is now `build`. The v3 helpers that v5 used
  (numeric spans and templates, CosmoPaperQA statistics) are inlined; `build_claims`, the v3 `analyse`, `analyse_v111`,
  `pilot_v5` and `grade_tpbench` are removed.
- **Data layout:** `data/v5/` is now `data/claimcheck/`, and `data/v5/cpqa_subset.json` is
  now `data/cpqa_subset.json`. `results/v5/<run>/` is now `results/<run>/`, and
  `results/v5/` (the v5 run itself) is now `results/reference/`. To migrate a checkout:

  ```bash
  mkdir -p data/claimcheck && mv data/v5/* data/claimcheck/ && mv data/claimcheck/cpqa_subset.json data/
  git show 3529560:cosmobench/config.json > data/claimcheck/pin.json   # the v5 build pin
  mv results/v5/<run> results/<run>            # each named run, then add results/<run>/pin.json
  ```

- Results of 2026-12-02 in the README: cosmoskill 1.3.0 against no plugin and 1.1.0, for
  Opus 5.5 and Haiku 5.5.

## 0.1.0 — 2026-11-25

Import of the cosmoskill benchmark harness (v5) as a package.
