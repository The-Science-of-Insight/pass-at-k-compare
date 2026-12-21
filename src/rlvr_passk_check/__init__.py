"""rlvr_passk_check 0.1.0: is a reinforcement-learned model ahead of or behind its base model at pass@k?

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
"""
import csv
import json
import sys

import numpy as np

__version__ = "0.1.0"
B_BOOT = 1000


def k_grid(n):
    """k = 1, 2, 4, ... up to n // 2 (the range over which pass@k is reported, as in the papers)."""
    ks, k = [], 1
    while k <= n // 2:
        ks.append(k)
        k *= 2
    return np.array(ks, dtype=int)


def passk_table(n, ks):
    """T[c, j] = unbiased pass@ks[j] for a problem with c correct out of n: 1 - C(n-c,k)/C(n,k)."""
    ks = np.asarray(ks, dtype=int)
    kmax = int(ks.max())
    c = np.arange(n + 1)[:, None]
    j = np.arange(kmax)[None, :]
    num = (n - c - j).astype(float)
    ratio = np.where(num > 0, num / (n - j), 0.0)
    miss = np.cumprod(ratio, axis=1)          # miss[c, k-1] = C(n-c,k)/C(n,k)
    return 1.0 - miss[:, ks - 1]


def passk_curve(counts, n, ks):
    """Per-problem pass@k matrix (problems x len(ks)) from correct counts out of n samples."""
    counts = np.asarray(counts, dtype=int)
    return passk_table(n, ks)[counts]


def paired_band(d, rng, B=B_BOOT, level=0.95):
    """Paired difference d (problems x ks) -> mean, pointwise and simultaneous (sup-t) bands from a
    bootstrap over problems. Returns dict of arrays: mean, se, lo_point, hi_point, lo_sim, hi_sim, crit."""
    d = np.asarray(d, dtype=float)
    P = d.shape[0]
    m = d.mean(axis=0)
    idx = rng.integers(0, P, (B, P))
    W = np.bincount((idx + np.arange(B)[:, None] * P).ravel(), minlength=B * P).reshape(B, P).astype(float)
    mb = W @ d / P
    se = mb.std(axis=0, ddof=1)
    alpha = 1.0 - level
    lo_p = np.quantile(mb, alpha / 2, axis=0)
    hi_p = np.quantile(mb, 1 - alpha / 2, axis=0)
    safe = np.where(se > 0, se, np.inf)
    tmax = np.max(np.abs(mb - m) / safe, axis=1)
    crit = float(np.quantile(tmax, level))
    return {"mean": m, "se": se, "lo_point": lo_p, "hi_point": hi_p,
            "lo_sim": m - crit * se, "hi_sim": m + crit * se, "crit": crit}


def t_quantile(q, df):
    """Quantile of Student's t with df degrees of freedom, by numerical integration of the density."""
    from math import lgamma, pi
    x = np.linspace(0.0, 60.0, 600001)
    c = np.exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / np.sqrt(df * pi)
    dens = c * (1 + x * x / df) ** (-(df + 1) / 2)
    cdf = 0.5 + np.concatenate([[0.0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(x))])
    return float(np.interp(q, cdf, x))


def run_level_test(D, level=0.95):
    """D: (runs x ks) per-run mean pass@k differences on the same problems. Two-sided t interval over runs at
    each k, Bonferroni-corrected across the k grid. Returns dict: mean, lo, hi, crit.
    Warning: it ignores the shared base sample; see the module docstring."""
    D = np.asarray(D, dtype=float)
    R, K = D.shape
    m = D.mean(axis=0)
    se = D.std(axis=0, ddof=1) / np.sqrt(R)
    crit = t_quantile(1 - (1 - level) / (2 * K), R - 1)
    return {"mean": m, "lo": m - crit * se, "hi": m + crit * se, "crit": crit}


def combined_test(Dp, rng, level=0.95):
    """Dp: (runs x problems x ks) paired differences, every run against the same base sample. Interval for the
    recipe-level mean: run-averaged difference, se^2 = problem-bootstrap variance of the run average plus
    between-run variance of run means / runs, critical value t (runs - 1 df) Bonferroni-corrected over k."""
    Dp = np.asarray(Dp, dtype=float)
    R, P, K = Dp.shape
    b = paired_band(Dp.mean(axis=0), rng, level=level)
    s_run = Dp.mean(axis=1).std(axis=0, ddof=1)
    se = np.sqrt(b["se"] ** 2 + s_run ** 2 / R)
    crit = t_quantile(1 - (1 - level) / (2 * K), R - 1)
    return {"mean": b["mean"], "lo": b["mean"] - crit * se, "hi": b["mean"] + crit * se, "crit": crit}


def _check_counts(x, n, name):
    a = np.asarray(x)
    if a.ndim != 1 or a.size < 2:
        raise ValueError(f"{name}: need a 1-D array of correct counts for at least two problems")
    if not np.issubdtype(a.dtype, np.number) or np.any(~np.isfinite(a.astype(float))):
        raise ValueError(f"{name}: counts must be finite numbers")
    if np.any(a != np.round(a)) or np.any(a < 0) or np.any(a > n):
        raise ValueError(f"{name}: counts must be whole numbers between 0 and n={n}")
    return a.astype(int)


def compare(base, trained, n, boot=B_BOOT, seed=0, level=0.95):
    """Compare trained with base at pass@k. base: correct counts per problem (out of n). trained: counts for one
    run, or a list of runs on the same problems in the same order. Returns a JSON-ready dict."""
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("n must be a whole number of samples per problem, at least 2")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    if isinstance(boot, bool) or not isinstance(boot, (int, np.integer)) or boot < 100:
        raise ValueError("boot must be a whole number of bootstrap draws, at least 100")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a whole number, 0 or more")
    b = _check_counts(base, n, "base")
    runs = [trained] if np.asarray(trained, dtype=object).ndim == 1 else list(trained)
    runs = [_check_counts(r, n, f"trained run {i + 1}") for i, r in enumerate(runs)]
    if any(r.size != b.size for r in runs):
        raise ValueError("every trained run must have one count per base problem, in the same order")
    rng = np.random.default_rng(seed)
    ks = k_grid(n)
    Pb = passk_curve(b, n, ks)
    Dp = np.array([passk_curve(r, n, ks) - Pb for r in runs])
    out = {"version": __version__, "n": int(n), "problems": int(b.size), "runs": len(runs), "k": ks.tolist(),
           "pass_base": Pb.mean(axis=0).tolist(),
           "pass_trained_runs": [(Pb + d).mean(axis=0).tolist() for d in Dp]}
    band = paired_band(Dp.mean(axis=0), rng, B=boot, level=level)
    out["per_run_bands"] = []
    for d in Dp:
        pb = paired_band(d, rng, B=boot, level=level)
        out["per_run_bands"].append({"mean": pb["mean"].tolist(), "lo": pb["lo_sim"].tolist(),
                                     "hi": pb["hi_sim"].tolist()})
    if len(runs) >= 2:
        c = combined_test(Dp, rng, level=level)
        lo, hi, basis = c["lo"], c["hi"], "combined over runs and problems"
    else:
        lo, hi, basis = band["lo_sim"], band["hi_sim"], "one run: problems only (does not speak for the recipe)"
    ahead, behind = lo > 0, hi < 0
    out.update({"diff": band["mean"].tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "basis": basis,
                "ahead_k": ks[ahead].tolist(), "behind_k": ks[behind].tolist(),
                "crossover": bool(ahead.any() and behind.any()),
                "caveat": "Assumes the checker is correct; certifies nothing beyond k = n/2; no chance curve."})
    return out


def _read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "base" not in rows[0]:
        raise ValueError("CSV needs a header with a 'base' column and 'trained' or 'trained_1', 'trained_2', ...")
    cols = [c for c in rows[0] if c == "trained" or c.startswith("trained_")]
    if not cols:
        raise ValueError("CSV needs a 'trained' column (or trained_1, trained_2, ...)")
    try:
        base = [float(r["base"]) for r in rows]
        runs = [[float(r[c]) for r in rows] for c in cols]
    except (TypeError, ValueError):
        raise ValueError("every count in the CSV must be a number")
    return base, runs


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Is a trained model ahead of or behind its base at pass@k?")
    ap.add_argument("csv")
    ap.add_argument("--n", type=int, required=True, help="samples per problem per model")
    ap.add_argument("--boot", type=int, default=B_BOOT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        base, runs = _read_csv(a.csv)
        out = compare(base, runs[0] if len(runs) == 1 else runs, a.n, boot=a.boot, seed=a.seed)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main(sys.argv[1:])
