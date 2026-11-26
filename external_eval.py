"""Offline scoring and paired uncertainty on the locked list panel."""
from collections import Counter, defaultdict
import json
import numpy as np

from collect import atomic_json
from demo import SubjectRouter
from external_collect import CACHE, DIR, PROTOCOL, digest, verify
from open_set import pages
from routing import DATA, LABELS, ROOT, clean_subject


def samples(names):
    seen = {clean_subject(s) for page in pages(DATA) for s in page["subjects"]}
    groups = defaultdict(Counter)

    def append(name, period, subjects):
        for subject in subjects:
            key = clean_subject(subject)
            if period.startswith("2025"):
                seen.add(key)
            elif period.startswith("2026"):
                groups[key][name] += 1
            else:
                raise ValueError(period)

    for page in pages(DATA / "open-set"):
        append(page["list"], page["period"], page["subjects"])
    for name in names:
        for period in json.loads((CACHE / name / "periods.json").read_text()):
            append(name, period, json.loads((CACHE / name / (period + ".json")).read_text()))

    counts = defaultdict(Counter)
    rows = []
    for key, occurrences in sorted(groups.items()):
        for name, n in occurrences.items():
            count = counts[name]
            count["headings"] += n
            if not key:
                count["empty"] += n
            elif key in seen:
                count["historical"] += n
            elif len(occurrences) > 1:
                count["cross_list"] += n
            else:
                count["repeats"] += n - 1
                count["retained"] += 1
                if name in LABELS or name in names:
                    rows.append((key, name))
    for count in counts.values():
        assert sum(count.values()) == 2 * count["headings"]
    return rows, counts


def score(rows, cuts):
    router = SubjectRouter(use_similarity=True)
    assert router.threshold == cuts["confidence"] and router.minimum == cuts["similarity"]
    texts, labels = zip(*rows)
    prob = router.model.predict_proba(texts)
    pred = router.model.classes_[prob.argmax(axis=1)]
    confidence = prob.max(axis=1)
    base = confidence >= router.threshold
    joint = np.zeros(len(rows), dtype=bool)
    for label, anchors in router.anchors.items():
        ix = np.flatnonzero(base & (pred == label))
        for batch in range(0, len(ix), 64):
            i = ix[batch:batch + 64]
            vectors = router.encoder.transform([texts[j] for j in i])
            joint[i] = (vectors @ anchors.T).max(axis=1) >= router.minimum
    return np.asarray(labels), pred, dict(confidence=base,
            matched_confidence=confidence >= cuts["matched_confidence"], two_stage=joint)


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def main():
    verify()
    protocol = json.loads(PROTOCOL.read_text())
    for key, expected in protocol["sha256"].items():
        if digest(ROOT / key) != expected:
            raise ValueError(key)
    names = list(protocol["lists"])
    rows, flow = samples(names)
    labels, pred, masks = score(rows, protocol["thresholds"])
    known = np.isin(labels, LABELS)
    n = np.array([np.sum(labels == name) for name in names])
    active = n > 0
    panel = np.array(names)[active]
    sizes = n[active]
    if len(panel) < 2:
        raise ValueError("Insufficient lists for sensitivity analysis")
    ix = np.random.default_rng(2026).integers(len(panel), size=(10000, len(panel)))

    def summarize(accepted, sizes):
        return dict(micro=float(accepted.sum() / sizes.sum()), macro=float((accepted / sizes).mean()))

    results = {}
    boot = {}
    for key, mask in masks.items():
        hits = np.array([np.sum(mask & (labels == name)) for name in names])
        a = hits[active]
        auto = int((known & mask).sum())
        errors = int((known & mask & (pred != labels)).sum())
        coverage = auto / int(known.sum())
        risk = errors / auto if auto else None
        rates = summarize(a, sizes)
        b = dict(micro=a[ix].sum(axis=1) / sizes[ix].sum(axis=1),
                 macro=(a / sizes)[ix].mean(axis=1))
        boot[key] = b
        results[key] = dict(known=dict(n=int(known.sum()), accepted=auto, errors=errors,
            coverage=coverage, risk=risk), unseen=dict(n=int(n.sum()), accepted=int(a.sum()), **rates),
            by_list={name:dict(n=int(size), accepted=int(hit), rate=float(hit/size) if size else None)
                     for name, size, hit in zip(names, n, hits)},
            meets_all_targets=coverage >= .7 and risk is not None and risk <= .1 and rates["micro"] <= .2,
            bootstrap95={k:interval(v) for k,v in b.items()},
            leave_one_out={name:summarize(a[panel != name], sizes[panel != name]) for name in panel})

    delta = {}
    for control in ("matched_confidence", "confidence"):
        delta[control] = {k:dict(estimate=results["two_stage"]["unseen"][k]-results[control]["unseen"][k],
                                 ci95=interval(boot["two_stage"][k]-boot[control][k]))
                          for k in ("macro","micro")}
    atomic_json(DIR / "aggregates.json", dict(snapshot_sha256=digest(DIR / "snapshot.json"),
        flow=flow, policies=results, two_stage_minus_control=delta))


if __name__ == "__main__":
    main()
