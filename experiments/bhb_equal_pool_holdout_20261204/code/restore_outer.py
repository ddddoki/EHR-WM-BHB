"""Reproduce the signed fold from the source cache and export the authorized outer role."""
import argparse
from collections import defaultdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

CODE = Path(__file__).resolve().parents[3] / "模型代码"
sys.path.insert(0, str(CODE))
from scripts import extract_mimic_dka as ext
from scripts.bhb_expanded_protocol import fingerprint
from scripts.expansion_data import ANALYTES, make_window, record_dict
from scripts.prepare_bhb_expanded_folds import nested_folds, sha
from scripts.train_expanded_mh import stratified_split
from dka_ssm.real_data import LabRecord


def collapse(events):
    groups = defaultdict(list)
    for e in events:
        groups[e.sample, e.analyte, e.source if e.analyte == "bicarbonate_related" else ""].append(e)
    kept = []
    for group in groups.values():
        if len({(e.value, e.censoring) for e in group}) != 1:
            continue
        first, *rest = sorted(group, key=lambda e: (e.available, e.rid))
        for other in rest:
            first.aliases.extend([other, *other.aliases])
        kept.append(first)
    return kept


def old_stratum(events, end):
    if not any(e.analyte == "bhb" and e.censoring == "exact" and e.available <= end for e in events):
        return None
    origin = min(e.available for e in events)
    active = bhb = False
    for offset in range(0, 49, 4):
        cutoff = origin + timedelta(hours=offset)
        if cutoff > end:
            break
        if not any(cutoff-timedelta(hours=72) <= e.sample <= cutoff and e.available <= cutoff for e in events):
            continue
        exact = [e for e in events if cutoff < e.sample <= min(end, cutoff+timedelta(hours=12)) and e.censoring == "exact"]
        active |= bool(exact)
        bhb |= any(e.analyte == "bhb" for e in exact)
    return bhb, active


def restore(root, reference, output):
    cache_dir = root / "processed/dka_lab_cache_20261125"
    source = root / "shared_raw/mimiciv31"
    mapping = cache_dir / "mapping_locked.json"
    obj, items, bicarbonate = ext.load_mapping(source, mapping)
    cache, cm = ext.read_lab_cache(source, cache_dir, sha(mapping))
    original = json.loads((cache_dir / "split_manifest_PRIVATE.json").read_text())["splits"]
    assert len(original) == 224
    people = set(cm["candidate_subjects"])
    admissions, by_pid, demographics, _, _ = ext.read_context(source, people)
    codes = {(r["icd_version"], r["icd_code"]) for r in ext.csv_rows(ext.source_file(source,"d_icd_diagnoses"), ("icd_version","icd_code","long_title"))
             if "diabet" in r["long_title"].lower() and "ketoacidosis" in r["long_title"].lower()}
    coded = {r["hadm_id"] for r in ext.csv_rows(ext.source_file(source,"diagnoses_icd"), ("subject_id","hadm_id","icd_version","icd_code"))
             if r["subject_id"] in people and (r["icd_version"],r["icd_code"]) in codes}
    old, records, windows, features = {}, {}, [], {}
    with sqlite3.connect(cache.as_uri()+"?mode=ro", uri=True) as db:
        conflicts = {r[0] for r in db.execute("SELECT record_id FROM labs WHERE record_id <> '' GROUP BY record_id HAVING COUNT(DISTINCT subject_id)>1")}
        for pid in sorted(people):
            raw = [json.loads(r[0]) for r in db.execute("SELECT raw FROM labs WHERE subject_id=?", (pid,))]
            links = ext.specimen_admission_links(raw, admissions)
            events = []
            for r in raw:
                e, *_ = ext.parse_event(r, items, obj, admissions, by_pid[pid], "structured", "evidence", links)
                if e.rid in conflicts:
                    e.errors.add("conflicting_record_id_across_subjects")
                events.append(e)
            valid = defaultdict(list)
            for e in ext.resolve_duplicates(events)[0]:
                if not e.errors and e.analyte in ANALYTES and (e.analyte != "bicarbonate_related" or e.source == bicarbonate):
                    valid[e.hadm].append(e)
            f = dict(bhb_eligible=False, history_bhb_pair=False, dka_coded=False)
            for stay in ext.hospital_observation_windows(by_pid[pid]):
                if (ext.estimated_age(demographics.get(pid), stay.start) or 0) < 18:
                    continue
                events = [e for e in valid[stay.hadm] if stay.start <= e.sample <= stay.end]
                prior = old_stratum(events, stay.end)
                if prior is not None:
                    before = old.get(pid, (False,False))
                    old[pid] = tuple(a or b for a,b in zip(prior,before))
                events = collapse(events)
                if not any(e.analyte == "bhb" and e.censoring == "exact" for e in events):
                    continue
                f["dka_coded"] |= stay.hadm in coded
                labs = [LabRecord(pid,stay.hadm,e.sample,e.available,e.analyte,e.value,e.source,e.specimen,e.rid,
                                  -1 if e.censoring == "left" else 0,tuple(sorted({a.rid for a in e.aliases}))) for e in events]
                records.update({r.record_id:record_dict(r) for r in labs})
                available = [r.available_time for r in labs if r.available_time <= stay.end]
                if not available:
                    continue
                for step in range(0,49,4):
                    cut = min(available)+timedelta(hours=step)
                    if cut > stay.end:
                        break
                    w = make_window(labs, pid, stay.hadm, cut, stay.end)
                    targets = {records[i]["analyte"] for i in w["target_record_ids"] if records[i]["censoring"] == 0}
                    if not w["history_record_ids"] or not targets.intersection(("bhb","glucose")):
                        continue
                    f["bhb_eligible"] |= "bhb" in targets
                    f["history_bhb_pair"] |= "bhb" in targets and any(records[i]["analyte"]=="bhb" for i in w["history_record_ids"])
                    features[pid] = f
                    windows.append(w)
    earlier = stratified_split({p:(p in original,*v) for p,v in old.items()}, 20261125)
    development = {p for roles in (original,earlier) for p,x in roles.items() if x != "test"}
    _, folds = nested_folds({p:v for p,v in features.items() if p in development})
    train = sorted(p for p,v in folds[0].items() if v == "train")
    ref = json.loads(reference.read_text(encoding="utf-8"))
    hashes = dict(train_patient_ids_sha256=fingerprint(train), patient_assignment_sha256=fingerprint(folds[0]))
    if not all(ref[k] == v for k,v in hashes.items()):
        raise ValueError(f"Frozen roles did not reproduce: earlier={len(old)}, development={len(development)}, roles={len(folds[0])}. No output written.")
    # Verify the entire canonical record stream before computing any model score.
    canonical = hashlib.sha256()
    for rid in sorted(records):
        canonical.update((json.dumps(records[rid],separators=(",",":"))+"\n").encode())
    assert canonical.hexdigest() == ref["files_sha256"]["records_PRIVATE.jsonl"]
    for role,folder in (("outer_evaluation",output),):
        people = {p for p, r in folds[0].items() if r == role}
        selected = [w for w in windows if w["patient_id"] in people]
        assert len(people) == 184 and len(selected) == 1940
        assert people == {w["patient_id"] for w in selected}
        for oldrole,sub in (("train",""), ("inner_validation","inner_validation")):
            previous = root/"verified_fold"/sub
            cert = json.loads((previous/"verified.json").read_bytes())
            assert cert["role"] == oldrole and cert["patient_assignment_sha256"] == hashes["patient_assignment_sha256"]
            with (previous/"windows_PRIVATE.jsonl").open() as stream:
                old_people = {json.loads(line)["patient_id"] for line in stream}
            assert old_people == {p for p,r in folds[0].items() if r == oldrole}
            assert not old_people & people
        folder.mkdir(parents=True,exist_ok=True)
        used = {i for w in selected for key in ("history_record_ids","target_record_ids") for i in w[key]}
        for name,rows in (("windows",selected),("records",(records[i] for i in sorted(used)))):
            path = folder / (name+"_PRIVATE.jsonl")
            with path.with_suffix(".tmp").open("w",encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row,separators=(",",":"))+"\n")
            path.with_suffix(".tmp").replace(path)
        report = dict(**hashes, role=role,role_hash=fingerprint(sorted(people)), canonical_sha256=canonical.hexdigest(),
                      patients=len(people), windows=len(selected),files={k:sha(folder/k) for k in ("windows_PRIVATE.jsonl","records_PRIVATE.jsonl")})
        (folder/"verified.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root","reference","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    restore(args.root.resolve(), args.reference, args.output)
