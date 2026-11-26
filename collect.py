"""Collect redacted subject headings from W3C public archive indexes."""
import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
from html.parser import HTMLParser
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, HTTPRedirectHandler, Request

LISTS = ("www-style", "w3c-wai-ig", "www-international", "public-webapps")
BASE = "https://lists.w3.org/Archives/Public/"
MONTH = "(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
PERIOD = re.compile(r"(\d{4}" + MONTH + MONTH + r"?)/subject\.html")
EMAIL = re.compile(r"""(?i)(?:mailto:)?[\w.!#$%&'*+/=?^_`{|}~-]+@[\w.-]+""")
LINK = re.compile(r"""(?ix)(?:\b[a-z][a-z0-9+.-]*://|\bwww\.|(?<!:)//)[^\s<>"']+
    |\b(?:[\w-]+\.)+[a-z]{2,63}\b(?:[/:?#][^\s<>"']*)?""")


def redact(text):
    return " ".join(LINK.sub("[URL]", EMAIL.sub("[EMAIL]", text)).split())


class Inventory(HTMLParser):
    def __init__(self, first_year=2012, last_year=2025):
        super().__init__()
        self.first_year=first_year
        self.last_year=last_year
        self.periods = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            match = PERIOD.fullmatch(dict(attrs).get("href") or "")
            if match and self.first_year <= int(match[1][:4]) <= self.last_year:
                self.periods.add(match[1])


class Subjects(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside = False
        self.closed = False
        self.parts = None
        self.subjects = []

    def handle_starttag(self, tag, attrs):
        classes = (dict(attrs).get("class") or "").split()
        if tag == "main" and "messages-list" in classes:
            self.inside = True
        if self.inside and tag == "h2" and "heading" in classes:
            if self.parts is not None:
                raise ValueError("unclosed heading")
            self.parts = []

    def handle_data(self, data):
        if self.parts is not None:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "h2" and self.parts is not None:
            subject = redact("".join(self.parts))
            if subject:
                self.subjects.append(subject)
            self.parts = None
        if tag == "main" and self.inside:
            self.inside = False
            self.closed = True


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Fetcher:
    def __init__(self):
        self.opener = build_opener(NoRedirect())
        self.next_request = 0

    def read(self, url):
        for attempt in range(5):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 1
            delay = 2 ** attempt
            try:
                req = Request(url, headers={"User-Agent": "W3C-subject-index-collector/1"})
                with self.opener.open(req, timeout=30) as response:
                    return response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")
            except HTTPError as exc:
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                    raise
                retry = exc.headers.get("Retry-After", "")
                if retry.isdigit():
                    delay = max(delay, int(retry))
                elif retry:
                    try:
                        delay = max(delay, parsedate_to_datetime(retry).timestamp() - time.time())
                    except (TypeError, ValueError, OverflowError):
                        pass
            except (URLError, TimeoutError, ConnectionError, IncompleteRead):
                if attempt == 4:
                    raise
            time.sleep(delay)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def inspect_page(path, info, expected_hash):
    try:
        raw = path.read_bytes()
        obj = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if expected_hash and digest != expected_hash:
            return None
        if not isinstance(obj, dict) or set(obj) != set(info) | {"subjects"}:
            return None
        if any(obj[k] != v for k, v in info.items()):
            return None
        subjects = obj["subjects"]
        if isinstance(subjects, list) and subjects and all(
            isinstance(s, str) and s and s == redact(s) for s in subjects
        ):
            return {"status": "ok", "count": len(subjects), "sha256": digest}
    except (FileNotFoundError, ValueError):
        pass
    return None


def run(args):
    fetch = Fetcher()
    manifest = args.data / "manifest.json"
    old = json.loads(manifest.read_text()) if manifest.exists() else {}
    pages = {}
    novel=("www-svg","public-privacy","public-credentials")
    for name in (LISTS+novel if args.open_set else LISTS):
        parser = Inventory(2025 if name in novel else 2026,2026) if args.open_set else Inventory()
        parser.feed(fetch.read(BASE + name + "/"))
        parser.close()
        if not parser.periods:
            raise ValueError(f"empty archive inventory: {name}")
        for period in sorted(parser.periods):
            if args.open_set and period[:4]=="2026" and any(m in period for m in ("Oct","Nov","Dec")):
                continue
            key = f"{name}/{period}"
            pages[key] = {"list": name, "period": period, "url": BASE + key + "/subject.html"}

    targets = set(args.page or pages)
    if targets - pages.keys():
        raise ValueError("unknown archive period: " + ", ".join(sorted(targets - pages.keys())))
    states = {}
    for key, info in pages.items():
        digest = old.get("pages", {}).get(key, {}).get("sha256")
        states[key] = inspect_page(args.data / "pages" / (key + ".json"), info, digest)
        if states[key] is None:
            states[key] = {"status": "pending"}
            if digest:
                states[key]["sha256"] = digest

    def checkpoint():
        done = sum(item["status"] == "ok" for item in states.values())
        atomic_json(manifest, {"inventory_utc": stamp, "expected": len(states),
                               "verified": done, "complete": done == len(states), "pages": states})

    stamp = datetime.now(timezone.utc).isoformat()
    checkpoint()
    for key in sorted(targets):
        if states[key]["status"] == "ok" or args.check:
            continue
        info = pages[key]
        try:
            parser = Subjects()
            parser.feed(fetch.read(info["url"]))
            parser.close()
            if not parser.closed or parser.parts is not None or not parser.subjects:
                raise ValueError("missing subjects or incomplete archive markup")
            path = args.data / "pages" / (key + ".json")
            atomic_json(path, dict(info, subjects=parser.subjects))
            state = inspect_page(path, info, None)
            if state is None:
                raise ValueError("page verification failed")
            states[key] = state
        except (OSError, ValueError, IncompleteRead) as exc:
            states[key].update(status="error", error=str(exc))
            print(key, exc, file=sys.stderr)
        checkpoint()
    ok = sum(states[k]["status"] == "ok" for k in targets)
    print(f"Selected {ok}/{len(targets)} verified; archive {sum(s['status']=='ok' for s in states.values())}/{len(states)}")
    return int(ok != len(targets))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    cli.add_argument("--page", action="append", metavar="LIST/PERIOD", help="repeat to select periods")
    cli.add_argument("--check", action="store_true", help="refresh inventory and verify files without downloading subject indexes")
    cli.add_argument("--open-set",action="store_true",help="collect the separate, frozen 2026 stress test")
    args = cli.parse_args()
    if args.open_set:
        args.data=args.data/"open-set"
    args.data.mkdir(parents=True, exist_ok=True)
    with (args.data / ".collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, IncompleteRead) as error:
        sys.exit(str(error))
