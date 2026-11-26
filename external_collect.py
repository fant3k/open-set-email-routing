"""Snapshot redacted W3C headings for the registered external panel."""
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from collect import BASE, Fetcher, Subjects, atomic_json

DIR = Path(__file__).resolve().parent / "external_stress"
PROTOCOL = DIR / "protocol.json"
CACHE = DIR / "snapshot"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Periods(HTMLParser):
    def __init__(self):
        super().__init__()
        self.valid_archive = False
        self.selected = set()

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href") or ""
        if not href.endswith("/subject.html"):
            return
        match = re.fullmatch(r"(\d{4})([A-Z][a-z]{2})([A-Z][a-z]{2})?/subject.html", href)
        if not match:
            if href.startswith(("2025", "2026")):
                raise ValueError(href)
            return
        year, first, last = match.groups()
        end = MONTHS.index(last or first)
        if end < MONTHS.index(first):
            raise ValueError(href)
        self.valid_archive = True
        if year == "2025" or (year == "2026" and end < 9):
            self.selected.add(href.split("/")[0])


def collect():
    protocol = json.loads(PROTOCOL.read_text())
    manifest = DIR / "snapshot.json"
    if manifest.exists():
        reference = json.loads(manifest.read_text())
        if reference["protocol"] != digest(PROTOCOL):
            raise ValueError("Protocol changed")
        if all((CACHE / key).is_file() for key in reference["files"]):
            verify()
            return
    fetch = Fetcher()
    hashes = {}
    for name in protocol["lists"]:
        root = CACHE / name
        inventory = root / "periods.json"
        if not inventory.exists():
            parser = Periods()
            parser.feed(fetch.read(BASE + name + "/"))
            parser.close()
            if not parser.valid_archive:
                raise ValueError(f"Missing period inventory for {name}")
            atomic_json(inventory, sorted(parser.selected))
        hashes[str(inventory.relative_to(CACHE))] = digest(inventory)
        for period in json.loads(inventory.read_text()):
            path = root / (period + ".json")
            if not path.exists():
                subjects = Subjects()
                subjects.feed(fetch.read(f"{BASE}{name}/{period}/subject.html"))
                subjects.close()
                if not subjects.closed or subjects.parts is not None or not subjects.subjects:
                    raise ValueError(f"Invalid subject index {name}/{period}")
                atomic_json(path, subjects.subjects)
            hashes[str(path.relative_to(CACHE))] = digest(path)
        print(name, flush=True)
    if manifest.exists():
        verify()
        return
    atomic_json(manifest, dict(protocol=digest(PROTOCOL), files=hashes))


def verify():
    manifest = json.loads((DIR / "snapshot.json").read_text())
    if digest(PROTOCOL) != manifest["protocol"]:
        raise ValueError("Protocol changed")
    expected_paths = set()
    for name in json.loads(PROTOCOL.read_text())["lists"]:
        key = f"{name}/periods.json"
        expected_paths.add(key)
        for period in json.loads((CACHE / key).read_text()):
            expected_paths.add(f"{name}/{period}.json")
    if expected_paths != set(manifest["files"]):
        raise ValueError("Snapshot inventory mismatch")
    for key, expected in manifest["files"].items():
        if digest(CACHE / key) != expected:
            raise ValueError(key)


if __name__ == "__main__":
    collect()
