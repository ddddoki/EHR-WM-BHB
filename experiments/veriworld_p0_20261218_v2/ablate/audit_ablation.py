"""Pure standard-library checks of the aggregate BHB ablation and quota results."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
BUDGETS = ("10", "25", "50", "75")
POINTS = (*BUDGETS, "mean")
POLICIES = "full no_sim no_gp neither best_fixed small broad mtgp calibrated history_only timing_only direct_V direct_MI IQR".split()
WINDOW_METRICS = ("patient_gain", "patient_mass", "patient_gain_at_mass", "patient_crps",
                  "window_gain", "window_mass", "window_gain_at_mass", "window_crps")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, keys):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {tuple(r[k] for k in keys.split()): r for r in rows}
    assert len(index) == len(rows) and index, path.name
    return index


def eq(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1.e-9, rel_tol=1.e-9), (a, b)


def interval(row, key, lo=None, hi=None):
    low = float(row[lo or key+"_low"])
    high = float(row[hi or key+"_high"])
    assert math.isfinite(low) and math.isfinite(high) and low <= high
    assert math.isfinite(float(row[key]))


def verified(path):
    check = json.loads((path/"verify.json").read_bytes())
    assert (check["patients"], check["windows"], check["resamples"]) == (132, 194, 4000)
    assert 0 <= check["max_quota_error"] < 1.e-9
    for f, sha in check["hashes"].items():
        assert digest(path/f) == sha, f
    return check


def means(index, fields):
    for key, row in index.items():
        if key[-1] == "mean":
            for field in fields:
                eq(row[field], sum(float(index[(*key[:-1], b)][field]) for b in BUDGETS)/4)


def check_main(path):
    info = verified(path)
    assert digest(path/"locks.json") == info["locks_sha256"]
    assert info["archived_values"] == 120 and info["max_archive_error"] < 1.e-9
    locks = json.loads((path/"locks.json").read_bytes())
    modes = info["modes"]
    assert modes in (["known"], ["known", "blind"]) and set(locks["folds"]) == set(modes)
    assert tuple(map(str, locks["budgets"])) == BUDGETS
    for mode, entries in locks["folds"].items():
        assert len(entries) == 5
        for i, entry in enumerate(entries):
            assert i == entry["fold"] and len(entry["cache_hashes"]) == 5
            assert entry["candidates"] == 1771 and 0 < entry["tied"] <= 1771
            assert len(entry["scores_sha256"]) == 64
            assert len(entry["fixed"]) == 4 and min(entry["fixed"]) >= 0
            eq(sum(entry["fixed"]), 1.)
            for k, weights in entry["weights"].items():
                assert len(weights) == 4
                for w in weights:
                    assert len(w) == (2 if k in ("neither", "no_gp") else 4)
                    assert min(w) >= 0
                    eq(sum(w), 1.)
            assert entry["weights"]["full"] == entry["weights"]["no_sim"]
            assert entry["weights"]["no_gp"] == entry["weights"]["neither"]

    gains = read(path/"gains.csv", "mode policy budget")
    folds = read(path/"folds.csv", "mode policy budget fold")
    reader = read(path/"reader.csv", "mode metric")
    diffs = read(path/"contrasts.csv", "left_mode left_policy right_mode right_policy budget")
    expected = {(m, k, b) for m in modes for k in POLICIES+(["time_seconds"] if m == "known" else [])
                for b in POINTS}
    assert set(gains) == expected and len(folds) == len(gains)*5
    means(gains, ("gain", "crps", "random_crps"))
    means(diffs, ("gain_diff", "crps_diff"))
    for mode in modes:
        hidden = float(reader[mode, "hidden"]["estimate"])
        delta = float(reader[mode, "delta"]["estimate"])
        eq(hidden-float(reader[mode, "read"]["estimate"]), delta)
        eq(100*delta/hidden, reader[mode, "reduction_percent"]["estimate"])
        eq(delta-float(reader[mode, "anticipated"]["estimate"]), reader[mode, "underestimation"]["estimate"])
    for (mode, k), r in reader.items():
        interval(r, "estimate", "low", "high")
        if mode == "blind_minus_known":
            eq(r["estimate"], float(reader["blind", k]["estimate"])-float(reader["known", k]["estimate"]))

    expected_diffs = set()
    for (mode, name, b), r in gains.items():
        interval(r, "gain", "low", "high")
        interval(r, "crps")
        interval(r, "random_crps", "random_low", "random_high")
        eq(r["gain"], float(r["random_crps"])-float(r["crps"]))
        rate = float(b)/100 if b != "mean" else .4
        eq(r["random_crps"], float(reader[mode, "hidden"]["estimate"])-rate*float(reader[mode, "delta"]["estimate"]))
        byfold = [folds[mode, name, b, str(i)] for i in range(5)]
        assert sum(int(y["patients"]) for y in byfold) == 132
        for field in ("gain", "crps"):
            eq(r[field], sum(float(y[field])*int(y["patients"])/132 for y in byfold))
        if name != "full":
            expected_diffs.add((mode, "full", mode, name, b))
        if mode == "blind":
            expected_diffs.add(("blind", name, "known", name, b))
    assert expected_diffs == set(diffs)
    for (m, k, n, p, b), r in diffs.items():
        interval(r, "gain_diff", "low", "high")
        interval(r, "crps_diff", "crps_low", "crps_high")
        for field in ("gain", "crps"):
            eq(r[field+"_diff"], float(gains[m, k, b][field])-float(gains[n, p, b][field]))
        if m == n:
            eq(r["low"], -float(r["crps_high"]))
            eq(r["high"], -float(r["crps_low"]))
        v = [float(folds[m, k, b, str(i)]["gain"])-float(folds[n, p, b, str(i)]["gain"]) for i in range(5)]
        assert int(r["wins"]) == sum(x > 1.e-10 for x in v)
        assert int(r["losses"]) == sum(x < -1.e-10 for x in v)
        assert int(r["ties"]) == sum(abs(x) <= 1.e-10 for x in v)
    print("Verified", len(gains), "gains and", len(diffs), "paired comparisons")
    return info, gains


def check_windows(path, info, gains):
    check = verified(path)
    assert check["locked_sha256"] == info["locks_sha256"]
    assert check["reproduced_values"] == 6*len(gains) and check["max_ref_error"] < 1.e-9
    rows = read(path/"summary.csv", "mode quota policy budget")
    diffs = read(path/"contrasts.csv", "kind left_mode left_quota left_policy right_mode right_quota right_policy budget")
    assert len(rows) == check["rows"] == 2*len(gains) and len(diffs) == check["pairs"]
    means(rows, WINDOW_METRICS)
    means(diffs, WINDOW_METRICS)
    expected = set()
    for (mode, quota, policy, b), r in rows.items():
        orig = gains[mode, policy, b]
        for name in WINDOW_METRICS:
            interval(r, name)
        assert 0 <= float(r["patient_mass"]) <= 1 and 0 <= float(r["window_mass"]) <= 1
        for suffix in ("", "_low", "_high"):
            eq(r[quota+"_mass"+suffix], float(b)/100 if b != "mean" else .4)
            eq(r[quota+"_gain"+suffix], r[quota+"_gain_at_mass"+suffix])
            if quota == "patient":
                eq(r["patient_gain"+suffix], orig[suffix[1:] if suffix else "gain"])
                eq(r["patient_crps"+suffix], orig["crps"+suffix])
        eq(float(r["patient_gain"])+float(r["patient_crps"]), orig["random_crps"])
        if quota == "window":
            expected.add(("quota", mode, quota, policy, mode, "patient", policy, b))
            if policy != "full":
                expected.add(("policy", mode, quota, "full", mode, quota, policy, b))
            if mode == "blind":
                expected.add(("mode", mode, quota, policy, "known", quota, policy, b))
    assert expected == set(diffs)
    for (kind, m, q, k, n, s, p, b), r in diffs.items():
        for metric in WINDOW_METRICS:
            interval(r, metric)
            eq(r[metric], float(rows[m, q, k, b][metric])-float(rows[n, s, p, b][metric]))
    print("Verified", len(rows), "quota rows and", len(diffs), "paired comparisons")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE/"both")
    parser.add_argument("--window", type=Path)
    args = parser.parse_args()
    info, gains = check_main(args.directory)
    if args.window:
        check_windows(args.window, info, gains)
