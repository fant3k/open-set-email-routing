"""Offline consistency checks on saved output. Does not train or contact an API."""
import json
from pathlib import Path
import math
from collections import Counter

ROOT=Path(__file__).resolve().parent
YEARS=(2019,2022,2025)

def read(name):
    return json.loads((ROOT/"results"/name).read_text())

def run():
    corpus=read("corpus.json");budgets=read("label_budget.json")["results"]
    assert {r["method"] for r in budgets}=={"word_char","encoder_linear","encoder_centroid"}
    groups=Counter((r["per_class"],r["method"]) for r in budgets)
    assert all(n == (1 if b=="all" else 5) for (b,m),n in groups.items())
    for r in budgets: assert 0<=r["macro_f1"]<=1
    for y in YEARS:
        rec=read(f"year-{y}.json");a=rec["selective"]["test"]
        n=sum(rec["support"]["test"].values())
        assert n==corpus[str(y)]["retained"]==a["total"] and a["errors"]<=a["accepted"]<=n
        assert math.isclose(a["coverage"],a["accepted"]/n)
        for method,values in rec["models"].items():
            cm=values["confusion"]
            assert len(cm)==4 and all(len(row)==4 for row in cm)
            assert sum(map(sum,cm))==n
            assert math.isclose(sum(cm[i][i] for i in range(4))/n,values["accuracy"])
            f1=sum(2*cm[i][i]/(den or 1) for i in range(4) if (den:=sum(cm[i])+sum(row[i] for row in cm)))/4
            assert math.isclose(f1,values["macro_f1"])
        near=read("robustness.json")["years"][str(y)]["groups"]
        assert near["near"]["n"]+near["below_near"]["n"]==n
        by=read("slices.json")[str(y)]["by_list"]
        assert sum(v["accepted"] for v in by.values())==a["accepted"]
        assert sum(v["errors"] for v in by.values())==a["errors"]
    if (ROOT/"results/open_set.json").exists():
        d=read("open_set.json")
        for p in d["policies"].values():
            assert sum(v["n"] for v in p["by_list"].values())==p["known"]["n"]+p["unseen"]["n"]==d["counts"]["retained"]
            assert p["unseen"]["accepted"]==p["unseen"]["errors"]
            assert p["known"]["accepted"]+p["unseen"]["accepted"]==sum(v["accepted"] for v in p["by_list"].values())
    print("PASS historical folds, confusion matrices, F1, selective coverage and errors, budget runs and evaluated slices.")

if __name__=="__main__":
    run()
