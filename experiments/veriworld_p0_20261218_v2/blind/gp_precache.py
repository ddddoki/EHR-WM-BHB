"""Run the same blind MTGP fits independently of the GPU reader workers."""
import time
import itertools

import numpy as np
import torch

import mtexpert
from nested import root, SEEDS, cohort, log, digest, save, read

folder = root / "gp_PRIVATE"
tasks = [(0,)] + list(itertools.combinations(range(5), 2)) + [(j,) for j in range(1, 5)]


def setup_gp():
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.cuda.set_per_process_memory_fraction(.055)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    assert SEEDS == mtexpert.SEEDS
    return cohort()


def signature():
    return {f: digest(root / f) for f in ("mtexpert.py", "nested.py", "gp_precache.py")}


def indices(a, held):
    mask = np.isin(a["fold"], held)
    tr, te = np.flatnonzero(~mask), np.flatnonzero(mask)
    assert set(a["pid"][tr]).isdisjoint(a["pid"][te])
    assert set(a["draw"][tr]).isdisjoint(a["draw"][te])
    return tr, te


def load_gp(path, tr, te, held):
    state = read(path)
    assert state.get("blind_target") is True and state["held"] == held
    assert state["seeds"] == SEEDS and state["source"] == signature()
    assert np.array_equal(tr, state["tr"]) and np.array_equal(te, state["te"])
    mt = state["mt"]
    assert mt.is_cuda and mt.dtype == torch.float64 and mt.shape == (len(te),)
    assert torch.isfinite(mt).all() and mt.min() >= -1.e-12
    return mt


def main():
    a = setup_gp()
    folder.mkdir(exist_ok=True)
    mtexpert.mt_scores(*indices(a, (0, 1)), smoke=True)
    log("mt_gradient_pass", gpu=torch.cuda.get_device_name())
    for i, held in enumerate(tasks):
        tr, te = indices(a, held)
        path = folder / f"g{i}.pt"
        if path.exists():
            load_gp(path, tr, te, held)
            log("mt_reused", held=held)
            continue
        start = time.monotonic()
        mt = mtexpert.mt_scores(tr, te).detach()
        save(path, dict(held=held, tr=tr, te=te, mt=mt, seeds=SEEDS,
                        blind_target=True, source=signature()))
        assert torch.equal(mt, load_gp(path, tr, te, held))
        log("mt_finished", held=held, done=i+1, total=len(tasks),
            elapsed=round(time.monotonic()-start, 2),
            peak_MB=torch.cuda.max_memory_allocated() // 2**20)
    log("mt_done")


if __name__ == "__main__":
    main()
