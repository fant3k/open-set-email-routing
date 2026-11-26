"""Frozen 2026 open-set stress test with per-list error accounting."""
from collections import Counter, defaultdict
import hashlib
import json
import joblib
import numpy as np
from routing import ROOT, DATA, OUT, LABELS, clean_subject, load_topics, save, split
from label_budget import encode

def pages(folder):
    m=json.loads((folder/"manifest.json").read_text())
    if not m["complete"]: raise ValueError("Incomplete archive")
    ref=ROOT/"reference"/("open_checksums.json" if folder.name=="open-set" else "page_checksums.json")
    if ref.exists() and json.loads(ref.read_text())!={k:v["sha256"] for k,v in m["pages"].items()}:
        raise ValueError("The archive changed since the reference snapshot")
    for key,record in sorted(m["pages"].items()):
        b=(folder/"pages"/(key+".json")).read_bytes()
        if hashlib.sha256(b).hexdigest()!=record["sha256"]: raise ValueError("Page hash changed")
        yield json.loads(b)

def prospective():
    # Include historical ambiguous topics as well as retained ones in the exclusion set.
    seen={clean_subject(s) for p in pages(DATA) for s in p["subjects"]}
    groups=defaultdict(list); counts=Counter()
    for p in pages(DATA/"open-set"):
        yr=int(p["period"][:4])
        if yr==2025:
            seen.update(clean_subject(s) for s in p["subjects"])
        else:
            assert yr==2026
            for s in p["subjects"]:
                groups[clean_subject(s)].append(p["list"])
    rows=[]
    for txt,dests in sorted(groups.items()):
        counts["headings"]+=len(dests)
        if not txt: counts["empty"]+=len(dests)
        elif txt in seen: counts["seen"]+=len(dests)
        elif len(set(dests))!=1: counts["ambiguous"]+=len(dests)
        else:
            counts["repeats"]+=len(dests)-1;counts["retained"]+=1
            rows.append(dict(text=txt,label=dests[0],id=hashlib.sha256(txt.encode()).hexdigest()))
    if sum(v for k,v in counts.items() if k!="headings")!=counts["headings"]: raise ValueError("Count mismatch")
    if len({r["label"] for r in rows})<2:raise ValueError("Insufficient observed lists")
    return rows,counts

def distances(train,tr,rows,x,model):
    prob=model.predict_proba([r["text"] for r in rows])
    pred=model.classes_[prob.argmax(1)]; best=np.zeros(len(rows))
    y=np.array([r["label"] for r in train])
    for label in LABELS:
        candidates=tr[y==label].T
        ids=np.flatnonzero(pred==label)
        for start in range(0,len(ids),64):
            i=ids[start:start+64]
            best[i]=(x[i]@candidates).max(1)
    return pred,prob.max(1),best

def evaluate(accepted,pred,labels):
    known=np.isin(labels,LABELS)
    def group(m):
        n=int(m.sum());auto=m&accepted;a=int(auto.sum());err=int(((labels!=pred)&auto).sum())
        return dict(n=n,accepted=a,errors=err,coverage=a/n if n else None,risk=err/a if a else None)
    a=group(known);b=group(~known)
    mix={}
    for share in [.01,.1,.3,.5]:
        cov=(1-share)*a["coverage"]+share*b["coverage"]
        error=(1-share)*a["errors"]/a["n"]+share*b["accepted"]/b["n"]
        mix[str(share)]=dict(coverage=cov,conditional_error=error/cov if cov else None)
    passed=a["coverage"]>=.70 and a["risk"] is not None and a["risk"]<=.10 and b["coverage"]<=.20
    return dict(known=a,unseen=b,meets_all_targets=passed,by_list={l:group(labels==l) for l in sorted(set(labels))},mixture=mix)

def main():
    corpus,_=load_topics();tr,val,_=split(corpus,2025);test,counts=prospective()
    model,cut=joblib.load(OUT/"router.joblib")
    # The geometric comparison uses samples separately encoded by the frozen model.
    # Cosines are evaluated against historical train rows only.
    emb=encode(tr+val+test)
    a,b=len(tr),len(tr)+len(val)
    np.savez_compressed(OUT/"novelty_index.npz", vectors=emb[:a], classes=np.array([r["label"] for r in tr]))
    _,vc,vs=distances(tr,emb[:a],val,emb[a:b],model)
    pred,conf,sim=distances(tr,emb[:a],test,emb[b:],model)
    eligible=vc>=cut
    simcut=float(np.quantile(vs[eligible],.1,method="lower"))
    joint=eligible&(vs>=simcut)
    alternatives=np.unique(np.r_[cut,vc[eligible],1.01])
    matched=min(alternatives,key=lambda c:(abs(int((vc>=c).sum())-int(joint.sum())),c))
    policies={"confidence":conf>=cut,"two_stage":(conf>=cut)&(sim>=simcut),
              "matched_confidence":conf>=matched,"refer_all":np.zeros(len(test),bool)}
    labels=np.array([r["label"] for r in test])
    known=np.isin(labels,LABELS)
    def curve(base,score):
        # Full operating curve for the observed test mix. No operating threshold
        # selected with these labels is fed back into the deployed model.
        points=[]
        for t in np.r_[np.inf,np.unique(score[base])[::-1]]:
            mask=base&(score>=t)
            points.append(dict(known_accepted=int((mask&known).sum()),
                               unseen_accepted=int((mask&~known).sum())))
        return points
    curves={"confidence":curve(np.ones(len(test),bool),conf),
            "two_stage":curve(conf>=cut,sim)}
    desired=int((known&policies["two_stage"]).sum())
    matched_point=min(curves["confidence"],key=lambda point:abs(point["known_accepted"]-desired))
    model_hash=hashlib.sha256((OUT/"router.joblib").read_bytes()).hexdigest()
    save(OUT/"open_set.json",dict(period="2026 Jan-Sep",counts=counts,model_sha256=model_hash,
         test_curves=curves,retrospective_confidence_match=matched_point,thresholds=dict(confidence=cut,
         similarity=simcut,matched_confidence=matched),validation_known=dict(n=len(val),base=int(eligible.sum()),
         joint=int(joint.sum()),matched=int((vc>=matched).sum())),policies={k:evaluate(v,pred,labels) for k,v in policies.items()}))
    print("Known and unseen stress test complete", dict(Counter(labels)))
if __name__=="__main__":
    main()
