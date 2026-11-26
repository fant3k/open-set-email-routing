"""Offline second-organization refit and forward test."""
from collections import Counter, defaultdict
import hashlib
import json
import re

from archive import CACHE, HERE, NAMES, P, atomic_json, digest, entries, snapshot
import joblib
import numpy as np
from label_budget import SentenceEncoder, model_files
from routing import choose_cutoff, fit_model

KNOWN = P["known"]
SPLITS = ("train", "validation", "test")
DEST = re.compile(r"\b(?:" + "|".join(n.replace("-", " ") for n in NAMES) + r")\b")


def family(text):
    tokens = text.split()
    words = {w for w in tokens if w.isalpha()}
    if len(words) < 4:
        return ("exact", text)
    if any(any(c.isdigit() for c in w) for w in tokens):
        words.add("#")
    return ("near", *sorted(words))


def corpus():
    groups = {s: defaultdict(lambda: defaultdict(Counter)) for s in SPLITS}
    flow = {s: {name: Counter() for name in NAMES} for s in SPLITS}
    missing = []
    for name, month in entries():
        year = int(month[:4])
        split = "test" if year == 2026 else "validation" if year == 2025 else "train"
        page = json.loads((CACHE / f"{name}/{month}.json").read_text())
        if page["status"] != 200:
            missing.append([name,month,page["status"]])
            continue
        for key in page["keys"]:
            text = " ".join(DEST.sub(" ", key).split())
            c = flow[split][name]
            c["indexed"] += 1
            if text:
                groups[split][family(text)][name][text] += 1
            else:
                c["empty"] += 1
    return select(groups, flow), flow, missing


def select(groups, flow):
    seen = set()
    rows = defaultdict(list)
    for split in SPLITS:
        for key, lists in sorted(groups[split].items()):
            for name, variants in lists.items():
                c = flow[split][name]
                n = sum(variants.values())
                if key in seen:
                    c["historical"] += n
                elif len(lists) > 1:
                    c["cross_list"] += n
                elif split != "test" and name not in KNOWN:
                    c["historical_only"] += n
                else:
                    c["exact_repeat"] += n - len(variants)
                    c["near_repeat"] += len(variants) - 1
                    rows[split].append(dict(text=min(variants), label=name))
        seen.update(groups[split])
    capped = []
    for name in KNOWN:
        pool = sorted((r for r in rows["train"] if r["label"] == name),
                      key=lambda r: hashlib.sha256(r["text"].encode()).digest())
        capped.extend(pool[:1000])
        flow["train"][name]["cap_excluded"] += max(0, len(pool)-1000)
    rows["train"] = capped
    for split in SPLITS:
        for row in rows[split]:
            flow[split][row["label"]]["used"] += 1
        for c in flow[split].values():
            assert sum(c.values()) == 2*c["indexed"]
    return rows


def predict(model, anchors, encoder, rows, threshold):
    texts = [r["text"] for r in rows]
    probs = model.predict_proba(texts)
    pred = model.classes_[probs.argmax(axis=1)]
    conf = probs.max(axis=1)
    sim = np.full(len(rows), -np.inf)
    for name, bank in anchors.items():
        ids = np.flatnonzero((pred == name) & (conf >= threshold))
        if len(ids):
            vectors = encoder.transform([texts[i] for i in ids])
            for start in range(0,len(ids),128):
                part = slice(start,start+128)
                sim[ids[part]] = (vectors[part] @ bank.T).max(axis=1)
    return pred, conf, sim


def calibrate(conf, sim, threshold):
    eligible = conf >= threshold
    if not eligible.any():
        return None, 1.01
    cut = float(np.quantile(sim[eligible], .1, method="lower"))
    count = (eligible & (sim >= cut)).sum()
    alternatives = np.unique(np.r_[threshold, conf[eligible], 1.01])
    matched = min(alternatives, key=lambda c: (abs((conf >= c).sum() - count), c))
    return cut, float(matched)


def rate(k,n):
    return k/n if n else None


def wilson(k,n):
    if not n:
        return None
    p = k/n
    z = 1.95996398454
    scale = 1 + z*z/n
    center = (p + z*z/(2*n))/scale
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/scale
    return [max(0, center-half), min(1, center+half)]


def stats(mask, y, pred, accept):
    a = mask & accept
    n, routed, errors = map(int, [mask.sum(), a.sum(), (a & (y != pred)).sum()])
    return dict(n=n, accepted=routed, errors=errors, coverage=rate(routed,n),
                risk=rate(errors,routed), coverage_ci=wilson(routed,n), risk_ci=wilson(errors,routed))


def summarize(y, pred, accept):
    known = np.isin(y, KNOWN)
    per = {k:stats(y==k,y,pred,accept) for k in NAMES}
    blocks = {k:stats(mask,y,pred,accept) for k,mask in
              [("known",known),("unseen",~known),("mixed",np.ones(len(y),bool))]}
    for key, names in [("known",KNOWN),("unseen",P["unseen"]),("mixed",NAMES)]:
        for metric in ("coverage","risk"):
            rates = [per[n][metric] for n in names if per[n][metric] is not None]
            blocks[key]["macro_"+metric] = float(np.mean(rates)) if rates else None
    k,u = blocks["known"], blocks["unseen"]
    goals = [k["coverage"] is not None and k["coverage"] >= .70,
             k["risk"] is not None and k["risk"] <= .10,
             u["coverage"] is not None and u["coverage"] <= .20]
    return dict(by_list=per, **blocks, goals=goals, meets_all=all(goals))


def cluster_intervals(per):
    rng = np.random.default_rng(41)
    draws = []
    for names in (KNOWN,P["unseen"]):
        counts = np.array([[per[k][j] for j in ("n","accepted","errors")] for k in names])
        draws.append(counts[rng.integers(len(names),size=(10000,len(names)))].sum(axis=1))
    out = {}
    for name, data in zip(("known","unseen","mixed"),[*draws,draws[0]+draws[1]]):
        n,a,e = data.T
        out[name] = {}
        for key,num,den in [("coverage",a,n),("risk",e,a)]:
            valid = den > 0
            out[name][key] = dict(valid=int(valid.sum()), ci=np.quantile(num[valid]/den[valid],
                                  [.025,.975]).tolist() if valid.any() else None)
    return out


def main():
    snapshot()
    rows, flow, missing = corpus()
    tr, val, test = (rows[k] for k in SPLITS)
    print("Training and evaluating", list(map(len,[tr,val,test])), flush=True)
    model = fit_model("combined",tr)
    encoder = SentenceEncoder(model_files(allow_download=False))
    vectors = encoder.transform([r["text"] for r in tr])
    labels = np.array([r["label"] for r in tr])
    anchors = {name:vectors[labels==name] for name in KNOWN}
    vprob = model.predict_proba([r["text"] for r in val])
    vy = np.array([r["label"] for r in val])
    cut = choose_cutoff(vprob.max(1), model.classes_[vprob.argmax(1)] == vy)
    vp, vc, vs = predict(model, anchors, encoder, val, cut)
    simcut, matched = calibrate(vc, vs, cut)

    # Keep the fitted private vocabulary and anchors in the ignored cache.
    bundle = CACHE / "mixed-router.joblib"
    tmp = bundle.with_suffix(".tmp")
    joblib.dump(dict(model=model, anchors=anchors, confidence=cut, similarity=simcut,
                     encoder_sha256=P["sha256"]["data/encoder/model.onnx"],
                     snapshot=digest(HERE/"snapshot.json")), tmp, compress=3)
    tmp.replace(bundle)

    def masks(conf, sim):
        return dict(confidence=conf>=cut, matched=conf>=matched,
                    joint=(conf>=cut)&(sim >= (np.inf if simcut is None else simcut)),
                    refer_all=np.zeros(len(conf),bool))

    pred, conf, sim = predict(model, anchors, encoder, test, cut)
    y = np.array([r["label"] for r in test])
    policies = {k:summarize(y,pred,m) for k,m in masks(conf,sim).items()}
    result = dict(snapshot=digest(HERE/"snapshot.json"), flow=flow, missing=missing,
                  thresholds=dict(confidence=cut,similarity=simcut,matched=matched),
                  validation={k:stats(np.ones(len(vc),bool),vy,vp,m) for k,m in masks(vc,vs).items()},
                  policies=policies, joint_bootstrap=cluster_intervals(policies["joint"]["by_list"]))
    atomic_json(HERE/"aggregates.json",result)
    from mixed_report import render
    render(result)


if __name__ == "__main__":
    main()
