"""Prepare the blinded inputs used by the external B3 adapters."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bhb_b3_two_selectors_20261207"))
import select_reports as archived


def main():
    train_cases, _, means, scales = archived.read(archived.TMP / "bhb_five/cases_PRIVATE.pgz")
    train = [r for r in train_cases if r["task"] == "B" and r["arm"] == "blind" and r["mode"] == "natural"]
    outer_cases = archived.read(archived.TMP / "bhb_fixed_risk_five_20261204/outer-rows_PRIVATE.gz")
    outer = [r for r in outer_cases["B"] if r["mode"] == "natural"]
    assert not {r["pid"] for r in train} & {r["pid"] for r in outer}
    assert all(all(t <= 0 for t, _ in r["seq"]) and 0 < r["ps"] <= r["c"] + 1e-8 and r["c"] < r["t"]
               for r in train + outer)
    keys = archived.read(archived.TMP / "bhb_large_pretrain_20261204/train-B-keys_PRIVATE.gz")
    assert [archived.key(r) for r in train] == [archived.key(r) for r in keys if r["mode"] == "natural"]
    people, groups = np.unique([r["pid"] for r in train], return_inverse=True)
    assert (len(train), len(people), len(outer), len({r["pid"] for r in outer})) == (147, 102, 47, 30)
    repeated = Counter((r["pid"], r["target"]) for r in train)
    endpoints = Counter(p for p, _ in repeated)
    weights = np.array([1 / (endpoints[r["pid"]] * repeated[r["pid"], r["target"]]) for r in train])
    labels = np.array([r["y"] for r in train])
    panels = np.array([r["px"] for r in train])
    def history(rows):
        allowed = ("seq", "ps", "c", "t")
        return archived.inputs([{k: r[k] for k in allowed} for r in rows], False)[:, :-4]
    with np.load(archived.PRIVATE / "teacher_PRIVATE.npz", allow_pickle=False) as teacher:
        np.testing.assert_allclose(labels, teacher["y"], atol=3e-5, rtol=0)
        np.testing.assert_allclose((panels - means[2:]) / scales[2:], teacher["panel"], atol=3e-6, rtol=0)
        gains = teacher["gain"]
        folds = teacher["fold"]
    assert gains.shape == labels.shape and np.isfinite(gains).all()
    assert all(len(np.unique(folds[groups == g])) == 1 for g in range(len(people)))
    output = archived.TMP / HERE.name
    output.mkdir(exist_ok=True)
    temp = output / "input-build_PRIVATE.npz"
    np.savez_compressed(temp, x_train=history(train), x_outer=history(outer), train_weight=weights / weights.mean(),
                        y_train=labels, panel_train=panels, group_train=groups, delta_train=gains, fold_train=folds)
    temp.replace(output / "input_PRIVATE.npz")
    print(f"Staged {len(people)} training patients and {len(outer)} blinded outer windows.")


if __name__ == "__main__":
    main()
