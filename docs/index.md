# pass-at-k-compare

[![CI](https://github.com/The-Science-of-Insight/pass-at-k-compare/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/pass-at-k-compare/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-pass-at-k-compare.svg)](https://pypi.org/project/soi-pass-at-k-compare/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/pass-at-k-compare/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, simultaneous pass@k bands rarely misjudged identical models with exact checkers.**

rlvr_passk_check, a Python tool, takes per-problem counts of correct answers from a base model and one or more trained runs and returns pass@k, a paired band across k, where the trained model is ahead or behind, and whether a crossover is certified. Use it to judge a reinforcement learning gain once the checker is audited. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `rlvr_passk_check`. Import it as `pass_at_k_compare`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Small-model fine-tuning case study (2026-12-15): [overview](https://insight.agenticstandardmodel.ai/slm/2026-12-15/case/) · [paper](https://insight.agenticstandardmodel.ai/slm/2026-12-15/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/slm/2026-12-15/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/slm/2026-12-15/case/graph/).

## Install

```bash
pip install soi-pass-at-k-compare
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import pass_at_k_compare
```

```bash
pass-at-k-compare --help          # or: python -m pass_at_k_compare --help
```

| Function |
|---|
| `k_grid(n)` |
| `passk_table(n, ks)` |
| `passk_curve(counts, n, ks)` |
| `paired_band(d, rng, B=B_BOOT, level=0.95)` |
| `t_quantile(q, df)` |
| `run_level_test(D, level=0.95)` |
| `combined_test(Dp, rng, level=0.95)` |
| `compare(base, trained, n, boot=B_BOOT, seed=0, level=0.95)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
rlvr_passk_check 0.1.0: is a reinforcement-learned model ahead of or behind its base model at pass@k?

Prototype from a Science of Insight case study (SLM Fine-Tuning, 2026-12-15). Tested only in simulation.

Give it, for the same problems, the number of correct answers out of n sampled answers from the base model and
from the trained model (one or more training runs of the same recipe). It returns the unbiased pass@k of each
model at k = 1, 2, 4, ... up to n/2, the paired difference (trained minus base) with a 95% band over problems
that is simultaneous across k, the k ranges where that band certifies the trained model ahead or behind, and,
with several runs, a combined recipe-level interval that also counts run-to-run variation.

When to trust it (in our simulations):
  * The simultaneous band kept the chance of certifying any difference between identical models near 5% at
    n = 16 to 256 on 500 problems and at n = 64 on 100 problems (the only n tested with 100 problems); a
    pointwise band at every k did not (up to about 15%).
  * It found a true crossover reliably only when n reached well past the true crossover k (n = 256 for a
    crossover near k = 32; n = 64 found it in 5% of benchmarks). Absence of a certified crossover is not
    evidence of no crossover when n is small.
When not to trust it:
  * One training run speaks only for that run. If runs of the same recipe differ, a single run's band certified
    differences that the recipe does not have in most runs (73% to 85% of runs in our simulations). Use several
    runs and combined_test(); it was conservative and had little power with five runs. The combined interval was
    tested only at five runs; its power at three runs is untested and likely very low.
  * A t interval over run means alone (run_level_test) ignores the shared base sample and certified a
    difference between identical models in 28% of benchmarks; do not use it as the only check.
  * The checker is taken as truth. A checker that accepts 1% of wrong answers from the trained model only made
    identical models look certified ahead in every simulated benchmark; one that accepts wrong answers from both
    models left a real crossover certified in only 52% of benchmarks at a 1% rate and 20% at 3%. Audit the
    checker against gold labels separately; this tool cannot detect checker error.
  * It does not compare against a chance curve (what a sampler that never reads the problem reaches at k), and
    reports nothing beyond k = n/2.

Python:
    import numpy as np, rlvr_passk_check as rpc
    out = rpc.compare(base_counts, trained_counts, n=64)            # one run
    out = rpc.compare(base_counts, [run1, run2, run3], n=64)         # several runs of one recipe
    print(out["ahead_k"], out["behind_k"], out["crossover"])
Command line (CSV with a header; columns base, trained or trained_1, trained_2, ...):
    python rlvr_passk_check.py counts.csv --n 64 [--boot 1000] [--seed 0]
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/pass-at-k-compare/](https://the-science-of-insight.github.io/pass-at-k-compare/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
