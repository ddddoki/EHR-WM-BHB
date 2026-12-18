"""Build work_PRIVATE exactly as extra.py, loading GP scores from gp_precache.py."""
import time
import numpy as np

from extra import setup, direction, check, src, private, read, save, ints, log
import gp_precache as gp


def gp_path(held):
    return gp.folder / f"g{gp.tasks.index(held)}.pt"


def augment(a, held, first):
    tr, te = gp.indices(a, held)
    mt = gp.load_gp(gp_path(held), tr, te, held)
    for j in held:
        inner = len(held) == 2
        o = next((i for i in held if i != j), j)
        name = f"i{o}_{j}" if inner else f"o{j}"
        t = read(src / (name + "_PRIVATE.pt"))
        check(o, j, t, a)
        rows = np.flatnonzero(a["fold"][te] == j)
        assert np.array_equal(tr, t["tr"]) and np.array_equal(t["ix"], te[rows])
        if first:
            assert direction.smoke(t)
            first = False
        aug = direction.augment(t, a, inner)
        aug["mt"] = mt[ints(rows)]
        assert set(aug) == ({"dis", "mt", "A"} if inner else {"dis", "mt"})
        assert ("blind" in t) == ("read" in t) == inner
        save(private / f"{name}.pt", dict(blind_target=True, ix=t["ix"], tr=tr, extra=aug))


def main():
    a = setup()
    for i, held in enumerate(gp.tasks):
        start = time.monotonic()
        augment(a, held, first=(i == 0))
        log("augmented", held=held, done=i+1, seconds=round(time.monotonic()-start, 2))
    log("done")


if __name__ == "__main__":
    main()
