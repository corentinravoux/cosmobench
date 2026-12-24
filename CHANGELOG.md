# Changelog

## 5.1.0 — unreleased

The harness runs with either plugin, cosmoskill or thcosmoskill. The v5 item set and the
stored runs are unchanged: `analyse` and `compare` give the same files byte for byte.

- **`cosmobench/plugin.py`** reads the plugin under test from its checkout: name, hub, prefix
  of the domain skills, bibliographies (`sources.tsv` or `.txt`, by column name). The commands,
  the gate, the isolation check, the pin and the item builder use it.
- Both personal layers (`~/.cosmoskill`, `~/.thcosmoskill`) are hidden and checked for leaks,
  and the judges are blinded to both names, whichever plugin is tested.
- Pins and answers record `plugin` and `plugin_commit`; pins with `cosmoskill_commit` are still read.
- **Item sets:** `BENCH_SET` names the set, `data/<set>/` (default `claimcheck`, the v5 set). The
  pin records it, and a run refuses the items of another set. `BENCH_REPO` names the checkout
  (`COSMOSKILL_REPO` still works).
- **Fixed:** the item builder counted every paper of the plugin's index as covered by the
  plugin, so K0 and B would have come out empty with cosmoskill 1.3 or later; and it found no
  bibliography in cosmoskill 1.3.2, whose tables are `.txt`. v5 was built on 1.1.0 and is not affected.
- **`cosmobench/theory.py`** drafts and verifies claims from the body of theory papers, values
  and conventions, beside the abstract types. Equations with one altered term were tried and dropped. Prototype only: no theory item set exists yet.
- The tests no longer need a cosmoskill checkout on disk (three failed in CI).
- `cost --project` counts the calls of the current item set instead of fixed numbers.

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
