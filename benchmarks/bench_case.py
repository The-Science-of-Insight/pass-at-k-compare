"""Benchmark case for rlvr_passk_check: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import pass_at_k_compare as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    k = 16
    base = rng.binomial(k, rng.random(n))
    trained = [rng.binomial(k, np.clip(base / k + 0.05, 0, 1)) for _ in range(3)]
    return lambda: tool.compare(base, trained, k, boot=200)
