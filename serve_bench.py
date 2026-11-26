"""Warm single-subject CPU replay with predictions checked against the batch experiment."""
import json
import platform
from time import perf_counter_ns
import numpy as np
from demo import SubjectRouter
from open_set import prospective
from routing import LABELS, OUT, save

def main():
    rows,_=prospective()
    ref=json.loads((OUT/"open_set.json").read_text())["policies"]
    result={}
    for name,dual in [("confidence",False),("two_stage",True)]:
        start=perf_counter_ns();router=SubjectRouter(dual);cold=(perf_counter_ns()-start)/1e6
        for q in ("color contrast and keyboard access","css transforms and font layout","unicode language tag"):
            router.predict(q)
        trials=[]
        for seed in (7,19,41):
            times=[];counts={k:dict(accepted=0,errors=0) for k in ref[name]["by_list"]}
            for idx in np.random.default_rng(seed).permutation(len(rows)):
                r=rows[idx]
                t=perf_counter_ns();decision=router.predict(r["text"]);times.append((perf_counter_ns()-t)/1e6)
                if decision["decision"]=="route":
                    c=counts[r["label"]];c["accepted"]+=1
                    c["errors"]+=int(decision["suggestion"]!=r["label"])
            for label,c in counts.items():
                benchmarks=ref[name]["by_list"][label]
                if any(c[k]!=benchmarks[k] for k in c):
                    raise ValueError(f"Single-subject decisions drifted for {name}/{label}: {c}")
            trials.append(dict(n=len(rows),seed=seed,p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95))))
        result[name]=dict(load_ms=cold,replays=trials)
    dest=OUT/("serving-"+platform.system().lower()+".json")
    save(dest,dict(platform=platform.system(),machine=platform.machine(),timing="warm service time, single worker, normalized subjects",
                   policies=result))
    print(dest)
if __name__=="__main__":
    main()
