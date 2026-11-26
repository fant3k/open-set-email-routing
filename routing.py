"""Historical evaluation of technical email subject routing with selective prediction."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"
OUT = ROOT/"results"
LABELS = ["public-webapps", "w3c-wai-ig", "www-international", "www-style"]
YEARS = [2019, 2022, 2025]
WORDS = {
    "public-webapps": "webapp webapps api javascript browser dom html event manifest serviceworker".split(),
    "w3c-wai-ig": "accessibility accessible disabilities disability blind wcag aria screenreader wai".split(),
    "www-international": "internationalization i18n unicode language bidi rtl encoding character script locale".split(),
    "www-style": "css layout selector font flexbox grid stylesheet styling property animation".split(),
}

def clean_subject(raw):
    s = unicodedata.normalize("NFKC", raw).casefold()
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\b(?:re|fwd?|aw|sv)\s*:", " ", s)
    s = re.sub(r"#\d+|\b\d+\b", " ", s)
    for label in LABELS:
        s = s.replace(label, " ")
    return " ".join(re.findall(r"[^\W_]+", s))

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)

def load_topics(data=DATA):
    manifest=json.loads((data/"manifest.json").read_text())
    if not manifest["complete"] or manifest["verified"] != manifest["expected"]:
        raise ValueError("Incomplete archive; resume collect.py")
    reference=ROOT/"reference"/"page_checksums.json"
    if reference.exists():
        current={k:v["sha256"] for k,v in manifest["pages"].items()}
        if current != json.loads(reference.read_text()):
            raise ValueError("Archive differs from the published corpus snapshot; inspect the page hashes before comparing results")
    buckets=defaultdict(list)
    for key in sorted(manifest["pages"]):
        path=data/"pages"/(key+".json")
        blob=path.read_bytes()
        digest=manifest["pages"][key]["sha256"]
        if hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError(f"Archive checksum mismatch in {key}")
        page=json.loads(blob)
        year=int(page["period"][:4])
        buckets[year].extend((page["list"],s) for s in page["subjects"])
    rows=[]; seen=set(); stats={}
    for year,items in sorted(buckets.items()):
        by_topic=defaultdict(list)
        stats[year]=c=Counter(headings=len(items))
        for label,raw in items:
            text=clean_subject(raw)
            if not text:
                c["empty"]+=1
            elif text in seen:
                c["seen_earlier"]+=1
            else:
                by_topic[text].append((label,raw))
        for text,group in sorted(by_topic.items()):
            seen.add(text)
            if len({l for l,_ in group})>1:
                c["ambiguous_headings"]+=len(group)
                continue
            label,raw=group[0]
            c["same_year_duplicates"]+=len(group)-1
            c["retained"]+=1
            rows.append(dict(id=hashlib.sha256(text.encode()).hexdigest(),year=year,label=label,text=text,raw=raw))
        if sum(v for k,v in c.items() if k!="headings")!=len(items):
            raise ValueError("Accounting mismatch")
    return rows,stats

def split(rows,year):
    return ([r for r in rows if r["year"]<year-1],
            [r for r in rows if r["year"]==year-1],
            [r for r in rows if r["year"]==year])

def fit_model(name,train,seed=41):
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=90000)
    features=word
    if name!="word":
        features=FeatureUnion([("word",word),("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),
                               sublinear_tf=True,min_df=3,max_features=120000))])
    model=make_pipeline(features, LogisticRegression(C=2,max_iter=350,solver="lbfgs",random_state=seed))
    labels=[r["label"] for r in train]
    if name=="shuffled":
        labels=np.random.default_rng(seed).permutation(labels)
    field="raw" if name=="tagged" else "text"
    return model.fit([r[field] for r in train],labels)

def keyword(text,majority):
    hits={label:len(set(text.split()) & set(words)) for label,words in WORDS.items()}
    best=max(hits.values())
    candidates=[k for k,v in hits.items() if v==best]
    return candidates[0] if len(candidates)==1 else majority

def wilson_upper(errors,n):
    if not n:
        return None
    z=1.64485362695; p=errors/n
    return (p+z*z/(2*n)+z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n)

def operating_point(conf,correct,threshold):
    m=conf>=threshold
    n=int(m.sum()); errors=int((~correct[m]).sum())
    return dict(accepted=n,total=len(conf),errors=errors,coverage=n/len(conf),
                risk=errors/n if n else None,risk_upper=wilson_upper(errors,n))

def choose_cutoff(conf,correct):
    for t in np.arange(50,100)/100:
        stats=operating_point(conf,correct,t)
        if stats["accepted"]>=50 and stats["risk_upper"]<=.10:
            return float(t)
    return 1.01

def metrics(labels,pred):
    cm=confusion_matrix(labels,pred,labels=LABELS)
    return dict(macro_f1=float(f1_score(labels,pred,labels=LABELS,average="macro",zero_division=0)),
                accuracy=float(accuracy_score(labels,pred)),confusion=cm.tolist(),
                recall={k:(float(cm[i,i]/cm[i].sum()) if cm[i].sum() else None) for i,k in enumerate(LABELS)})

def score_year(year,rows):
    train,val,test=split(rows,year)
    majority=Counter(r["label"] for r in train).most_common(1)[0][0]
    labels=np.array([r["label"] for r in test])
    by_method={}; predictions={}; selective={}
    for name in ["majority","keywords","word","combined","tagged","shuffled"]:
        if name=="majority":
            pred=[majority]*len(test)
        elif name=="keywords":
            pred=[keyword(r["text"],majority) for r in test]
        else:
            model=fit_model(name,train)
            field="raw" if name=="tagged" else "text"
            prob=model.predict_proba([r[field] for r in test])
            pred=model.classes_[prob.argmax(1)]
            if name=="combined":
                vp=model.predict_proba([r["text"] for r in val])
                vc=model.classes_[vp.argmax(1)]==[r["label"] for r in val]
                t=choose_cutoff(vp.max(1),vc)
                selective=dict(threshold=t,validation=operating_point(vp.max(1),vc,t),
                               test=operating_point(prob.max(1),pred==labels,t),
                               curve=[dict(threshold=float(v),**operating_point(prob.max(1),pred==labels,v))
                                      for v in np.arange(0,101,5)/100])
                if year==YEARS[-1]:
                    tmp=OUT/"router.tmp"
                    joblib.dump((model,t),tmp,compress=3)
                    tmp.replace(OUT/"router.joblib")
        by_method[name]=metrics(labels,pred)
        predictions[name]=list(pred)
    save(OUT/f"predictions-{year}.json",dict(id=[r["id"] for r in test],labels=list(labels),predictions=predictions))
    return dict(year=year,support={k:dict(Counter(r["label"] for r in subset))
                  for k,subset in [("train",train),("validation",val),("test",test)]},
                models=by_method,selective=selective)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--year",choices=YEARS,type=int,required=True)
    args=p.parse_args()
    rows,stats=load_topics()
    OUT.mkdir(exist_ok=True)
    save(OUT/"corpus.json",stats)
    result=score_year(args.year,rows)
    save(OUT/f"year-{args.year}.json",result)
    print(args.year, {k:round(v["macro_f1"],4) for k,v in result["models"].items()},flush=True)

if __name__=="__main__":
    main()
