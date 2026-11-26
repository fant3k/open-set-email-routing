"""Verify the frozen manifest and recompute rates from per-list counts, offline."""
from pathlib import Path
from statistics import mean
import hashlib
import json
import math

root = Path(__file__).resolve().parent
data = json.loads((root/"aggregates.json").read_text())
protocol = json.loads((root/"protocol.json").read_text())
snapshot = json.loads((root/"snapshot.json").read_text())
assert hashlib.sha256((root/"protocol.json").read_bytes()).hexdigest() == snapshot["protocol"]
assert hashlib.sha256((root/"snapshot.json").read_bytes()).hexdigest() == data["snapshot_sha256"]
for policy in data["policies"].values():
    lists = policy["by_list"]
    assert set(lists) == set(protocol["lists"])
    active = [v for v in lists.values() if v["n"]]
    n = sum(v["n"] for v in active)
    a = sum(v["accepted"] for v in active)
    assert n == policy["unseen"]["n"] and a == policy["unseen"]["accepted"]
    for label, point in policy["leave_one_out"].items():
        rest = [v for k,v in lists.items() if k!=label and v["n"]]
        assert math.isclose(point["micro"], sum(x["accepted"] for x in rest)/sum(x["n"] for x in rest))
        assert math.isclose(point["macro"], mean(x["accepted"]/x["n"] for x in rest))
print("Verified frozen protocols, panel counts and leave-one-list-out estimates.")
