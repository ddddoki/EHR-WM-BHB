"""Derive the same held-out laws as joint.py as each three-seed set becomes ready."""
import argparse
import itertools
import time

import numpy as np
import torch

import joint
from large import FULL, _load
from nested import root, SEEDS, cohort, digest, log, read, save

tasks = list(itertools.combinations(range(5), 2)) + [(i,) for i in range(5)]
dest = root / "large_PRIVATE"


def paths(i):
    return [root / "fullfit_PRIVATE" / f"s{i}_{s}.pt" for s in SEEDS]


def name(held, j):
    if len(held) == 1:
        return f"o{j}"
    outer = next(k for k in held if k != j)
    return f"i{outer}_{j}"


def process(a, i, first):
    held = tasks[i]
    z = [read(p) for p in paths(i)]
    mask = np.isin(a["fold"], held)
    ix = np.flatnonzero(mask)
    for seed, t in zip(SEEDS, z, strict=True):
        assert t.get("blind_target") is True and t["seed"] == seed
        assert np.array_equal(t["tr"], np.flatnonzero(~mask))
        assert np.array_equal(t["ix"], ix)
        assert torch.equal(t["mu"], z[0]["mu"]) and torch.equal(t["sd"], z[0]["sd"])
    if first:
        joint.probe(z)
    with torch.no_grad():
        for j in held:
            rows = a["fold"][ix] == j
            pack = joint.create(z, rows, ix[rows], a)
            assert pack["blind_target"] is True and not pack["x"]["ell"].count_nonzero()
            if len(held) == 2:
                pack["blind"], pack["read"] = joint.full_replay(pack, a)
            save(dest / (name(held, j) + "_PRIVATE.pt"), pack)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true", help="Also derive work_PRIVATE using gp_precache.py")
    parser.add_argument("--timeout", type=int, default=7200, help="Maximum seconds without progress")
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.set_num_threads(1)
    assert digest(FULL) == "ebae682279c85e18e2f9ec383b85472b8918c5ffef378e1abf4967b482bd1b93"
    a = cohort()
    inputs, order, people, folds = _load(FULL)
    assert all(not np.any(v["q"][:, 0]) for v in inputs.values())
    assert np.array_equal(people, a["pid"]) and np.array_equal(folds, a["fold"])
    assert np.allclose(inputs["B"]["q"][order], a["q"]) and not np.any(a["q"][:, 0])
    dest.mkdir(exist_ok=True)
    if args.extra:
        import extra_fast
    done, augmented = set(), set()
    last = time.monotonic()
    log("stream_start", extra=args.extra)
    while len(done) < len(tasks) or (args.extra and len(augmented) < len(tasks)):
        now = time.monotonic()
        pending = [i for i in range(len(tasks)) if i not in done]
        i = next((i for i in pending if all(p.exists() for p in paths(i))), None)
        if i is not None:
            process(a, i, first=not done)
            done.add(i)
            log("processed", task=i, held=tasks[i], done=len(done),
                seconds=round(time.monotonic()-now, 2), peak_MB=torch.cuda.max_memory_allocated() // 2**20)
        elif args.extra and (ready := [j for j in sorted(done - augmented)
                                      if extra_fast.gp_path(tasks[j]).exists()]):
            i = ready[0]
            extra_fast.augment(a, tasks[i], first=not augmented)
            augmented.add(i)
            log("augmented", held=tasks[i], done=len(augmented), seconds=round(time.monotonic()-now, 2))
        else:
            if now-last > args.timeout:
                raise TimeoutError(f"No progress. Pending reader tasks {pending}, pending GP tasks {sorted(done-augmented) if args.extra else []}")
            time.sleep(2)
            continue
        last = time.monotonic()
    log("stream_done", joint=len(done), augmented=len(augmented))


if __name__ == "__main__":
    main()
