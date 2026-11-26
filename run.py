"""Resumable single-worker queue. Independent temporal folds continue if one fails."""
from pathlib import Path
import sys
from queue_jobs import queue
from routing import ROOT, YEARS
import os
os.chdir(ROOT)
py=sys.executable
jobs=[("collect",[py,"collect.py"],[])]
for year in YEARS:
    jobs.append((str(year),[py,"routing.py","--year",str(year)],["collect"]))
jobs.extend([("robustness",[py,"robustness.py"],[str(y) for y in YEARS]),
             ("slices",[py,"slices.py"],[str(y) for y in YEARS]),
             ("label-budget",[py,"label_budget.py"],[str(y) for y in YEARS]),
             ("open-collect",[py,"collect.py","--open-set"],[]),
             ("open-test",[py,"open_set.py"],["open-collect","label-budget","2025"]),
             ("serving",[py,"serve_bench.py"],["open-test"]),
             ("report",[py,"report.py"],["robustness","slices","label-budget","serving"]),
             ("audit",[py,"audit.py"],["report"])])
status=queue(jobs,Path("logs"))
print({k:v["status"] for k,v in status.items()})
sys.exit(int(any(x["status"]!="ok" for x in status.values())))
