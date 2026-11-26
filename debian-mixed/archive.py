import argparse
from concurrent.futures import ThreadPoolExecutor
import calendar
import re
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "independent-mail"))
from control import Fetcher, atomic_json, collect_month

P = json.loads((HERE / "protocol.json").read_text())
NAMES = P["known"] + P["unseen"]
CACHE = HERE / "cache"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for name, expected in P["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(name)


def entries():
    for name in NAMES:
        for year in range(2022, 2027):
            for m in range(1, 10 if year == 2026 else 13):
                yield name, f"{year}/{m:02}"


class EmptyMonth(Exception):
    pass


class MonthlyFetcher(Fetcher):
    def __init__(self, name, month):
        super().__init__()
        self.title = f"{name} {calendar.month_abbr[int(month[-2:])]} {month[:4]} by subject"
        self.first = f"https://lists.debian.org/{name}/{month}/subject.html"

    def read(self, url):
        html = super().read(url)
        if (url == self.first and re.search(r"<title>\s*" + re.escape(self.title) + r"\s*</title>", html, re.I)
                and re.search(r"There are 0 messages\. Page 1 of 1", html)
                and not re.search(r'href="msg\d+\.html"', html, re.I)):
            raise EmptyMonth
        return html


def snapshot(online=False):
    verify()
    manifest = HERE / "snapshot.json"
    lock = json.loads(manifest.read_text()) if manifest.exists() else None
    def read(item):
        name, month = item
        key = f"{name}/{month}.json"
        path = CACHE / key
        if not path.exists():
            if not online:
                raise FileNotFoundError(path)
            try:
                value = collect_month(MonthlyFetcher(name, month), name, month)
            except EmptyMonth:
                value = dict(status=200, pages=1, keys=[])
            if lock:
                blob = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
                if hashlib.sha256(blob).hexdigest() != lock["files"][key]:
                    raise ValueError(f"Archive changed: {key}")
            atomic_json(path, value)
        return key, digest(path)
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(read, entries()))
    current = dict(protocol=digest(HERE / "protocol.json"), files=files)
    if current != lock:
        if lock or not online:
            raise ValueError("Snapshot mismatch")
        atomic_json(manifest, current)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    snapshot(parser.parse_args().collect)
