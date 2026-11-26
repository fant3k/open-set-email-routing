"""Predeclared diagnostics on fixed predictions. Show workload and errors by list."""
from collections import Counter
import json
import re
import numpy as np
from sklearn.metrics import f1_score
from routing import LABELS, OUT, YEARS, fit_model, load_topics, save, split

MARKERS=re.compile(r"^\s*(?:re:\s*)*\[|#\d+|\b(?:issue|pr|pull request)\s*\d+|^\s*(?:minutes|agenda)\b",re.I)

def main():
    rows,_=load_topics();result={}
    for year in YEARS:
        tr,_,te=split(rows,year)
        model=fit_model("combined",tr)
        probs=model.predict_proba([r["text"] for r in te])
        pred=model.classes_[probs.argmax(1)]
        truth=np.array([r["label"] for r in te])
        ref=json.loads((OUT/f"predictions-{year}.json").read_text())
        if ref["id"]!=[r["id"] for r in te] or list(pred)!=ref["predictions"]["combined"]:
            raise ValueError("Test rows or model predictions changed since the main experiment")
        op=json.loads((OUT/f"year-{year}.json").read_text())["selective"]
        accepted=probs.max(1)>=op["threshold"]
        assert int(accepted.sum())==op["test"]["accepted"]
        has=np.array([bool(MARKERS.search(r["raw"])) for r in te])
        groups={}
        for name,mask in [("template_marker",has),("without_marker",~has)]:
            groups[name]=dict(n=int(mask.sum()),support=dict(Counter(truth[mask])),
                              f1=float(f1_score(truth[mask],pred[mask],labels=LABELS,average="macro",zero_division=0)) if mask.any() else None)
        by_list={}
        for label in LABELS:
            m=truth==label
            n=int(m.sum()); auto=accepted&m; count=int(auto.sum())
            by_list[label]=dict(total=n,accepted=count,errors=int(((pred!=truth)&auto).sum()),
                                coverage=count/n if n else None)
        result[year]=dict(slices=groups,by_list=by_list)
    save(OUT/"slices.json",result)

if __name__=="__main__":
    main()
