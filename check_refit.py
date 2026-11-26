"""Independently refit all temporal models, then compare every held-out prediction."""
import json
from pathlib import Path
import platform
import tempfile
import sklearn
import routing

def main():
    original=routing.OUT
    rows,_=routing.load_topics()
    info={}
    with tempfile.TemporaryDirectory() as temp:
        routing.OUT=Path(temp)
        try:
            for year in routing.YEARS:
                historic=json.loads((original/f"year-{year}.json").read_text())
                actual=routing.score_year(year,rows)
                expected=json.loads((original/f"predictions-{year}.json").read_text())
                observed=json.loads((routing.OUT/f"predictions-{year}.json").read_text())
                assert observed["id"]==expected["id"] and observed["labels"]==expected["labels"]
                info[year]={name:sum(a!=b for a,b in zip(observed["predictions"][name],p,strict=True))
                            for name,p in expected["predictions"].items()}
                assert actual["selective"]["test"]==historic["selective"]["test"]
        finally: routing.OUT=original
    routing.save(original/"refit.json",dict(platform=platform.system(),machine=platform.machine(),
                 sklearn=sklearn.__version__,differing_predictions=info))
    print(info)
if __name__=="__main__":
    main()
