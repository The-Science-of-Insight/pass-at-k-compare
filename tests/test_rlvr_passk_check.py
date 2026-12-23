"""Tests for rlvr_passk_check: it must reproduce the case study's four rounds exactly and refuse bad input.

Run: python test_rlvr_passk_check.py   (or pytest). The four-round reproduction takes about 90 seconds."""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile
from math import comb

import numpy as np

inv = load_study()
import pass_at_k_compare as rpc

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = ("k_grid", "passk_table", "passk_curve", "paired_band", "t_quantile", "run_level_test", "combined_test")


def _results():
    with open(os.path.join(HERE, "results.json")) as fh:
        return json.load(fh)


def _rerun_with_tool(rid):
    """Run one round of investigate.py with every shared function swapped for the tool's."""
    saved = {k: getattr(inv, k) for k in SHARED}
    try:
        for k in SHARED:
            setattr(inv, k, getattr(rpc, k))
        inv.SCALE = 1.0
        r = inv.ROUNDS[rid](np.random.default_rng([inv.SEED, int(rid[1])]))
        return inv._clean(r)
    finally:
        for k, v in saved.items():
            setattr(inv, k, v)


def _same_round(rid):
    want = dict(_results()["results"][rid])
    want.pop("seconds", None)
    got = _rerun_with_tool(rid)
    assert got == want, f"{rid} differs from results.json"


def test_round1_null_calibration():
    _same_round("R1")


def test_round2_power_and_reach():
    _same_round("R2")


def test_round3_training_runs():
    _same_round("R3")


def test_round4_checker():
    _same_round("R4")


def test_headline_numbers():
    r = _results()["results"]
    assert r["R1"]["false_any"]["P500_n256"]["simultaneous"] == 0.0475
    assert r["R1"]["false_any"]["P500_n256"]["pointwise"] == 0.145
    assert r["R2"]["cert"]["sharpen_n64"]["crossover"] == 0.05
    assert r["R2"]["cert"]["sharpen_n256"]["crossover"] == 1.0
    assert r["R3"]["five_runs"]["null_sa0"]["any"] == 0.28
    assert all(abs(v) < 0.005 for v in r["R3"]["true"]["null_sa03"].values())   # quadrature truth: no recipe effect
    assert r["R3"]["single_run"]["null_sa03"]["wrong"] == r["R3"]["single_run"]["null_sa03"]["any"]
    assert r["R4"]["cert"]["null_fp_trained_001"]["ahead_k1"] == 1.0


def test_estimator_matches_combinatorics():
    n, ks = 20, rpc.k_grid(20)
    T = rpc.passk_table(n, ks)
    for c in range(n + 1):
        for j, k in enumerate(ks):
            exact = 1 - comb(n - c, int(k)) / comb(n, int(k))
            assert abs(T[c, j] - exact) < 1e-12


def test_compare_one_and_several_runs():
    rng = np.random.default_rng(1)
    p = 1 / (1 + np.exp(-rng.normal(-1, 1.5, 300)))
    base = rng.binomial(32, p)
    out1 = rpc.compare(base, base.copy(), n=32, boot=200)
    assert out1["ahead_k"] == [] and out1["behind_k"] == [] and not out1["crossover"]
    runs = [rng.binomial(32, np.minimum(1, p + 0.2)) for _ in range(3)]
    out3 = rpc.compare(base, runs, n=32, boot=200)
    assert out3["runs"] == 3 and 1 in out3["ahead_k"] and out3["basis"].startswith("combined")


def test_bad_input():
    good = [1, 2, 3, 4]
    bad = [
        dict(base=[1, 2, 3, 40], trained=good, n=8),        # count above n
        dict(base=[1, 2, -1, 4], trained=good, n=8),        # negative
        dict(base=[1, 2.5, 3, 4], trained=good, n=8),       # not whole
        dict(base=[1, 2, 3, np.nan], trained=good, n=8),    # nan
        dict(base=good, trained=[1, 2, 3], n=8),            # length mismatch
        dict(base=good, trained=good, n=1),                 # n too small
        dict(base=[3], trained=[3], n=8),                   # one problem
        dict(base=good, trained=[good, [1, 2]], n=8),       # ragged runs
        dict(base=good, trained=good, n=8, boot=1),         # too few bootstrap draws (NaN band)
        dict(base=good, trained=good, n=8, boot=0),         # no bootstrap draws
        dict(base=good, trained=good, n=8, boot=99),        # below the minimum of 100
        dict(base=good, trained=good, n=8, boot=500.5),     # not whole
        dict(base=good, trained=good, n=8, seed=-1),        # negative seed
        dict(base=good, trained=good, n=8, seed=1.5),       # seed not whole
        dict(base=good, trained=good, n=8, seed="x"),       # seed not a number
    ]
    for kw in bad:
        try:
            rpc.compare(**kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad input {kw}")


def test_cli():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.csv")
        with open(path, "w") as fh:
            fh.write("base,trained\n" + "\n".join(f"{i % 9},{(i * 3) % 9}" for i in range(40)) + "\n")
        out = subprocess.run([sys.executable, rpc.__file__, path, "--n", "8",
                              "--boot", "100"], capture_output=True, text=True, check=True)
        assert json.loads(out.stdout)["k"] == [1, 2, 4]
        with open(path, "w") as fh:
            fh.write("base,other\n1,2\n3,4\n")
        bad = subprocess.run([sys.executable, rpc.__file__, path, "--n", "8"],
                             capture_output=True, text=True)
        assert bad.returncode != 0


def test_cli_bad_counts_one_line_error():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.csv")
        with open(path, "w") as fh:
            fh.write("base,trained\n1,2\n3,40\n")          # 40 is above n = 8
        bad = subprocess.run([sys.executable, rpc.__file__, path, "--n", "8"],
                             capture_output=True, text=True)
        assert bad.returncode != 0 and bad.stdout == ""
        lines = bad.stderr.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith("error: ") and "Traceback" not in bad.stderr


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print("ok  ", t.__name__)
        except Exception as e:
            failed += 1
            print("FAIL", t.__name__, repr(e))
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
