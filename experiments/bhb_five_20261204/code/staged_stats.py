import numpy as np
from collections import Counter,defaultdict
def patient_weights(rows):
    target_counts = Counter((r["pid"],r["target"]) for r in rows)
    targets_per_person = Counter(pid for pid,_ in target_counts)
    return np.array([1/(targets_per_person[r["pid"]]*target_counts[r["pid"],r["target"]]) for r in rows])

def patient_means(rows, field):
    groups = defaultdict(lambda:defaultdict(list))
    for r in rows:
        groups[r["pid"]][r["target"]].append(r[field])
    return {p:float(np.mean([np.mean(xs) for xs in ts.values()])) for p,ts in groups.items()}

def estimate(values):
    v = np.array(list(values),dtype=float)
    if not len(v):
        return dict(n=0,mean=None,ci95=None)
    rng = np.random.default_rng(20261202)
    interval = np.quantile(rng.choice(v,(4000,len(v))).mean(1),[.025,.975]).tolist() if len(v)>1 else None
    return dict(n=len(v),mean=float(v.mean()),ci95=interval)