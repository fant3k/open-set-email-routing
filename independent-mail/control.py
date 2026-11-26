"""Run from email-routing using .venv/bin/python -B independent-mail/control.py."""
import argparse
import calendar
from collections import Counter, defaultdict
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "data/debian-subjects"
sys.dont_write_bytecode = True
from debian_report import render
sys.path.insert(0, str(ROOT))
from collect import Fetcher, atomic_json, redact
from demo import SubjectRouter
from routing import clean_subject

P = json.loads((HERE / "protocol.json").read_text())
MONTHS = [f"{year}/{m:02}" for year, end in [(2025, 12), (2026, 9)] for m in range(1, end + 1)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Headings(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.keys = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == "ul":
            if not self.depth:
                self.keys.append(clean_subject(redact("".join(self.parts))))
                self.parts.clear()
            self.depth += 1

    def handle_endtag(self, tag):
        if tag == "ul" and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)


def collect_month(fetch, name, month):
    base = f"https://lists.debian.org/{name}/{month}/"
    title = f"{name} {calendar.month_abbr[int(month[-2:])]} {month[:4]} by subject"
    pending = {"subject.html"}
    pages = {}
    total = None
    while pending:
        page = min(pending)
        pending.remove(page)
        try:
            html = fetch.read(base + page)
        except HTTPError as e:
            if page == "subject.html" and e.code in (404, 410):
                return dict(status=e.code, pages=0, keys=[])
            raise
        if not re.search(r"<title>\s*" + re.escape(title) + r"\s*</title>", html, re.I):
            raise ValueError(f"Unrecognized index {base}{page}")
        number, count = map(int, re.search(r"Page (\d+) of (\d+)", html).groups())
        if total not in (None, count) or number in [v[0] for v in pages.values()]:
            raise ValueError(f"Inconsistent pagination {base}")
        total = count
        section = re.split(r"<hr>\s*</center>", html, maxsplit=1, flags=re.I)[1]
        section = re.split(r"<(?:center|hr)\b|<!--BNAVSTART", section, maxsplit=1, flags=re.I)[0]
        parser = Headings()
        parser.feed(section)
        parser.close()
        if parser.depth or not parser.keys or not any(parser.keys):
            raise ValueError(f"Invalid headings {base}{page}")
        pages[page] = number, parser.keys
        links = re.findall(r'href="(subject\d*\.html)"', html, re.I)
        pending.update(set(links) - pages.keys())
    if {v[0] for v in pages.values()} != set(range(1, total + 1)):
        raise ValueError(f"Incomplete pagination {base}")
    return dict(status=200, pages=total, keys=[k for _, keys in sorted(pages.values()) for k in keys])


def archive(online):
    manifest = HERE / "snapshot.json"
    locked = json.loads(manifest.read_text()) if manifest.exists() else None
    hashes = {}
    fetch = Fetcher()
    history = set()
    groups = defaultdict(Counter)
    availability = {}
    for name in P["lists"]:
        availability[name] = {}
        for month in MONTHS:
            key = name + "/" + month + ".json"
            path = CACHE / key
            if not path.exists():
                if not online:
                    raise FileNotFoundError(path)
                value = collect_month(fetch, name, month)
                encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
                if locked and hashlib.sha256(encoded).hexdigest() != locked["files"][key]:
                    raise ValueError(f"Live archive differs from frozen snapshot: {key}")
                atomic_json(path, value)
            hashes[key] = digest(path)
            if locked and hashes[key] != locked["files"][key]:
                raise ValueError(f"Snapshot changed: {key}")
            value = json.loads(path.read_text())
            availability[name][month] = value["status"]
            if month.startswith("2025"):
                history.update(value["keys"])
            else:
                for k in value["keys"]:
                    groups[k][name] += 1
    snapshot = dict(protocol=digest(HERE / "protocol.json"), files=hashes)
    if locked != snapshot:
        if locked or not online:
            raise ValueError("Snapshot mismatch")
        atomic_json(manifest, snapshot)
    return history, groups, availability


def w3c_keys():
    seen = set()
    for ref, folder in [("page", "data/pages"), ("open", "data/open-set/pages")]:
        checks = json.loads((ROOT / f"reference/{ref}_checksums.json").read_text())
        for key, expected in checks.items():
            path = ROOT / folder / (key + ".json")
            if digest(path) != expected:
                raise ValueError(key)
            seen.update(map(clean_subject, json.loads(path.read_text())["subjects"]))
    ext = ROOT / "external_stress"
    for key, expected in json.loads((ext / "snapshot.json").read_text())["files"].items():
        path = ext / "snapshot" / key
        if digest(path) != expected:
            raise ValueError(key)
        if path.name != "periods.json":
            seen.update(map(clean_subject, json.loads(path.read_text())))
    return seen


def select(groups, history, w3c, flow):
    for key, counts in sorted(groups.items()):
        reason = ("empty" if not key else "w3c" if key in w3c else
                  "history" if key in history else "cross_list" if len(counts) > 1 else None)
        for name, count in counts.items():
            flow[name]["headings"] += count
            if reason:
                flow[name][reason] += count
            else:
                flow[name]["repeats"] += count - 1
                flow[name]["retained"] += 1
                yield name, key


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--collect", action="store_true")
    for key, expected in P["sha256"].items():
        if digest(ROOT / key) != expected:
            raise ValueError(key)
    history, groups, availability = archive(args.parse_args().collect)
    router = SubjectRouter(use_similarity=True)
    assert (router.threshold, router.minimum) == tuple(P["thresholds"][k] for k in ("confidence", "similarity"))
    flow = {name: Counter() for name in P["lists"]}
    policies = {}
    hits = {mode: Counter() for mode in ("confidence", "joint")}
    for name, key in select(groups, history, w3c_keys(), flow):
        decision = router.predict(key)
        hits["confidence"][name] += decision.get("confidence", 0) >= router.threshold
        hits["joint"][name] += decision["decision"] == "route"
    for mode, counts in hits.items():
        rows = {}
        for name, c in flow.items():
            assert sum(c.values()) == 2 * c["headings"]
            n = c["retained"]
            a = int(counts[name])
            rows[name] = dict(n=n, accepted=a, rate=a/n if n else None)
        n = sum(r["n"] for r in rows.values())
        a = int(sum(counts.values()))
        rates = [r["rate"] for r in rows.values() if r["n"]]
        policies[mode] = dict(by_list=rows, accepted=a, n=n, micro=a/n, macro=sum(rates)/len(rates),
                              meets_micro_goal=a/n <= 0.20)
    result = dict(snapshot=digest(HERE / "snapshot.json"), availability=availability, flow=flow, policies=policies)
    atomic_json(HERE / "aggregates.json", result)
    render(result, HERE / "REPORT.md")


if __name__ == "__main__":
    main()
