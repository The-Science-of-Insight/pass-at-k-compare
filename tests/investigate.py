"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

SLM Fine-Tuning, issue 27 (2026-12-15), theme "rlvr-claims" (untrained-model pass@k, chance curves, checker
error rates and judge agreement each change or qualify the verdict on RLVR gains in small models). Our own
simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: when a team compares a reinforcement-learned small model with its base model from a fixed
number of sampled answers per problem, can a paired band over problems, simultaneous across k, tell where the
trained model is ahead or behind at pass@k, and when do few samples, a single training run or an imperfect
checker mislead that verdict? We set no expected answer. Each round's question was chosen after reading the
previous round's result (with the exceptions stated in the Declarations of log.json: rounds 3 and 4 were shaped
by quarter-scale runs, and round 3's truth was recomputed after review), and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting: a benchmark of P problems; each model has a true per-problem solve rate; we draw n samples per problem
from each model, count the correct ones, estimate pass@k with the unbiased estimator 1 - C(n-c,k)/C(n,k) at
k = 1, 2, 4, ..., n/2, and compare the trained model with its base by the per-problem paired difference,
bootstrapped over problems. passk_table(), passk_curve() and paired_band(), t_quantile(), run_level_test()
and combined_test()
are the functions the tool rlvr_passk_check.py packages; the tests check that the tool reproduces them exactly.
"""
import json, sys, time
import numpy as np

SEED, SCALE = 20261215, 1.0
MU, SD = -2.5, 2.0          # per-problem solve-rate logits of the base model: logit-normal, many hard problems
B_BOOT = 1000               # bootstrap resamples over problems


def reps(n):
    return max(20, int(n * SCALE))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ---------- the shared estimator and band (packaged by the tool) ----------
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


def wilson(x, n, z=1.959964):
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"lo": c - h, "hi": c + h}


def base_rates(rng, P):
    return sigmoid(rng.normal(MU, SD, P))


# ---------- rounds ----------
def round1(rng):
    """Exact null: trained and base share every per-problem rate. How often does a pointwise or a
    simultaneous 95% band certify the trained model ahead or behind at any k?"""
    conds = [(500, 16), (500, 64), (500, 256), (100, 64)]
    R = reps(400)
    out = {"reps": R, "boot": B_BOOT, "false_any": {}, "false_any_ci95": {}, "n_k": {}}
    for P, n in conds:
        ks = k_grid(n)
        hit = {"pointwise": 0, "simultaneous": 0, "pointwise_k1": 0}
        for _ in range(R):
            p = base_rates(rng, P)
            cb = rng.binomial(n, p)
            ct = rng.binomial(n, p)
            d = passk_curve(ct, n, ks) - passk_curve(cb, n, ks)
            b = paired_band(d, rng)
            hit["pointwise"] += int(np.any((b["lo_point"] > 0) | (b["hi_point"] < 0)))
            hit["simultaneous"] += int(np.any((b["lo_sim"] > 0) | (b["hi_sim"] < 0)))
            hit["pointwise_k1"] += int((b["lo_point"][0] > 0) | (b["hi_point"][0] < 0))
        key = f"P{P}_n{n}"
        out["false_any"][key] = {m: v / R for m, v in hit.items()}
        out["false_any_ci95"][key] = {m: wilson(v, R) for m, v in hit.items()}
        out["n_k"][key] = len(ks)
    return out


def true_diff(f_trained, ks, rng, N=400000):
    """Population pass@k difference (trained minus base) over the problem distribution, from N problems."""
    z = rng.normal(MU, SD, N)
    pb, pt = sigmoid(z), f_trained(z)
    return np.array([np.mean(1 - (1 - pt) ** k) - np.mean(1 - (1 - pb) ** k) for k in ks])


def sharpen(z):
    """Trained logit stretched around -3.5: problems the base solves sometimes get easier, the hardest harder."""
    return sigmoid(1.6 * (z + 3.5) - 3.5)


def expand(z):
    """Trained logit shifted up by 0.8 on every problem: ahead at every k, no crossover."""
    return sigmoid(z + 0.8)


def round2(rng):
    """Power and the reach of k: with a true crossover (sharpen) or none (expand), how often does the
    simultaneous band certify ahead at k = 1, behind somewhere, and a crossover, at n = 16, 64, 256?"""
    P, R = 500, reps(200)
    out = {"reps": R, "problems": P, "true": {}, "cert": {}, "cert_ci95": {}, "first_behind_k_median": {}}
    kall = 2 ** np.arange(0, 11)
    for name, f in (("sharpen", sharpen), ("expand", expand)):
        td = true_diff(f, kall, rng)
        out["true"][name] = {f"k{k}": v for k, v in zip(kall.tolist(), td)}
        neg = kall[td < 0]
        out["true"][name]["first_k_behind"] = int(neg[0]) if len(neg) else 0
        for n in (16, 64, 256):
            ks = k_grid(n)
            c = {"ahead_k1": 0, "behind_any": 0, "crossover": 0, "point_behind_any": 0}
            first = []
            for _ in range(R):
                z = rng.normal(MU, SD, P)
                cb = rng.binomial(n, sigmoid(z))
                ct = rng.binomial(n, f(z))
                b = paired_band(passk_curve(ct, n, ks) - passk_curve(cb, n, ks), rng)
                ahead, behind = b["lo_sim"] > 0, b["hi_sim"] < 0
                c["ahead_k1"] += int(ahead[0])
                c["behind_any"] += int(behind.any())
                c["crossover"] += int(ahead.any() and behind.any())
                c["point_behind_any"] += int((b["hi_point"] < 0).any())
                if behind.any():
                    first.append(int(ks[np.argmax(behind)]))
            key = f"{name}_n{n}"
            out["cert"][key] = {m: v / R for m, v in c.items()}
            out["cert_ci95"][key] = {m: wilson(v, R) for m, v in c.items()}
            out["first_behind_k_median"][key] = float(np.median(first)) if first else 0.0
    return out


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
    each k, Bonferroni-corrected across the k grid. Returns dict: mean, lo, hi, crit."""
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


def round3(rng):
    """One training run: each run of the same recipe moves every problem's logit by a run effect a_j ~ N(shift, sa).
    How often does one run's problem-level band certify a difference whose sign disagrees with the recipe-level
    truth (the difference averaged over runs), and how often do two five-run checks do so: a t interval over the
    runs' mean differences, and a combined interval that adds the problem-bootstrap variance of the run-averaged
    difference to the between-run variance?"""
    P, n, RUNS, R = 500, 64, 5, reps(100)
    ks = k_grid(n)
    out = {"reps": R, "runs": RUNS, "problems": P, "n": n, "ks": ks, "true": {}, "single_run": {},
           "single_run_ci95": {}, "five_runs": {}, "five_runs_ci95": {},
           "combined": {}, "combined_ci95": {}}
    scen = {"null_sa0": (0.0, 0.0), "null_sa015": (0.0, 0.15), "null_sa03": (0.0, 0.3), "shift03_sa03": (0.3, 0.3)}
    for name, (shift, sa) in scen.items():
        z = rng.normal(MU, SD, 200000)
        if sa > 0:
            rng.normal(shift, sa, 200)   # drawn and discarded: keeps the benchmark draws of the first recorded run
        # Recipe-level truth: average over the run effect a ~ N(shift, sa) by 40-point Gauss-Hermite quadrature.
        # (The first recorded run averaged over 200 random draws of a, whose error was the size of the threshold.)
        gx, gw = np.polynomial.hermite_e.hermegauss(40)
        a, wa = shift + sa * gx, gw / gw.sum()
        pb = sigmoid(z)
        base_k = np.array([np.mean(1 - (1 - pb) ** k) for k in ks])
        tr_k = wa @ np.array([[np.mean(1 - (1 - sigmoid(z + aj)) ** k) for k in ks] for aj in a])
        td = tr_k - base_k
        out["true"][name] = {f"k{k}": v for k, v in zip(ks.tolist(), td)}
        sign = np.sign(np.where(np.abs(td) < 0.005, 0.0, td))   # |true| under half a point counts as no difference
        c1 = {"any": 0, "wrong": 0}
        c5 = {"any": 0, "wrong": 0}
        cc = {"any": 0, "wrong": 0}
        for _ in range(R):
            z = rng.normal(MU, SD, P)
            cb = rng.binomial(n, sigmoid(z))
            Pb = passk_curve(cb, n, ks)
            Dm, Dp = [], []
            for j in range(RUNS):
                aj = rng.normal(shift, sa)
                ct = rng.binomial(n, sigmoid(z + aj))
                d = passk_curve(ct, n, ks) - Pb
                Dm.append(d.mean(axis=0))
                Dp.append(d)
                b = paired_band(d, rng)
                cert = np.where(b["lo_sim"] > 0, 1, np.where(b["hi_sim"] < 0, -1, 0))
                c1["any"] += int(np.any(cert != 0))
                c1["wrong"] += int(np.any((cert != 0) & (cert != sign)))
            t = run_level_test(np.array(Dm))
            cert = np.where(t["lo"] > 0, 1, np.where(t["hi"] < 0, -1, 0))
            c5["any"] += int(np.any(cert != 0))
            c5["wrong"] += int(np.any((cert != 0) & (cert != sign)))
            cb_ = combined_test(np.array(Dp), rng)
            cert = np.where(cb_["lo"] > 0, 1, np.where(cb_["hi"] < 0, -1, 0))
            cc["any"] += int(np.any(cert != 0))
            cc["wrong"] += int(np.any((cert != 0) & (cert != sign)))
        out["single_run"][name] = {m: v / (R * RUNS) for m, v in c1.items()}
        out["single_run_ci95"][name] = {m: wilson(v, R * RUNS) for m, v in c1.items()}
        out["five_runs"][name] = {m: v / R for m, v in c5.items()}
        out["five_runs_ci95"][name] = {m: wilson(v, R) for m, v in c5.items()}
        out["combined"][name] = {m: v / R for m, v in cc.items()}
        out["combined_ci95"][name] = {m: wilson(v, R) for m, v in cc.items()}
    out["t_crit_5runs"] = t_quantile(1 - 0.05 / (2 * len(ks)), RUNS - 1)
    return out


def checked_counts(rng, n, p, fp, fn=0.0):
    """Correct counts as an imperfect checker reports them: each sample is truly correct with probability p;
    the checker rejects a correct sample with probability fn and accepts a wrong one with probability fp."""
    true_c = rng.binomial(n, p)
    return rng.binomial(true_c, 1 - fn) + rng.binomial(n - true_c, fp)


def round4(rng):
    """Imperfect checker: with the true sharpen crossover (round 2) or an exact null, what happens to the
    certified verdict when the checker accepts wrong answers at the same rate for both models, or only for
    the trained model (a reward hack learned in training), or rejects some correct answers?"""
    P, n, R = 500, 256, reps(150)
    ks = k_grid(n)
    out = {"reps": R, "problems": P, "n": n, "ks": ks, "cert": {}, "cert_ci95": {}, "first_behind_k_median": {},
           "observed_k1": {}}
    scen = {  # name: (truth, base fp, trained fp, fn)
        "sharpen_exact": ("sharpen", 0.0, 0.0, 0.0),
        "sharpen_fp_both_001": ("sharpen", 0.01, 0.01, 0.0),
        "sharpen_fp_both_003": ("sharpen", 0.03, 0.03, 0.0),
        "sharpen_fn_both_02": ("sharpen", 0.0, 0.0, 0.2),
        "sharpen_fp_trained_002": ("sharpen", 0.0, 0.02, 0.0),
        "null_fp_trained_001": ("null", 0.0, 0.01, 0.0),
        "null_fp_trained_002": ("null", 0.0, 0.02, 0.0),
    }
    for name, (truth, fpb, fpt, fn) in scen.items():
        c = {"ahead_k1": 0, "ahead_any": 0, "behind_any": 0, "crossover": 0}
        first, k1 = [], []
        for _ in range(R):
            z = rng.normal(MU, SD, P)
            pt = sharpen(z) if truth == "sharpen" else sigmoid(z)
            cb = checked_counts(rng, n, sigmoid(z), fpb, fn)
            ct = checked_counts(rng, n, pt, fpt, fn)
            b = paired_band(passk_curve(ct, n, ks) - passk_curve(cb, n, ks), rng)
            ahead, behind = b["lo_sim"] > 0, b["hi_sim"] < 0
            c["ahead_k1"] += int(ahead[0])
            c["ahead_any"] += int(ahead.any())
            c["behind_any"] += int(behind.any())
            c["crossover"] += int(ahead.any() and behind.any())
            k1.append(b["mean"][0])
            if behind.any():
                first.append(int(ks[np.argmax(behind)]))
        out["cert"][name] = {m: v / R for m, v in c.items()}
        out["cert_ci95"][name] = {m: wilson(v, R) for m, v in c.items()}
        out["first_behind_k_median"][name] = float(np.median(first)) if first else 0.0
        out["observed_k1"][name] = float(np.mean(k1))
    return out


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    """sha256 of this file, so the article can show which code produced its numbers (None in a browser)."""
    try:
        import hashlib
        with open(__file__, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
