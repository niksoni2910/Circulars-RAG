#!/usr/bin/env python3
"""Download NPCI UPI and RuPay circulars, and later only new or revised files.

circulars/manifest.csv records every downloaded circular, one row per site ID.
Its "status" column is current, consolidated or withdrawn. The site's main list
also contains consolidated and withdrawn circulars, so use that column (not the
folder name) to tell them apart. Files are never moved or deleted.

Each run that downloads something also copies those PDFs into
updates/<date-time>/ so that only the new ones need to be indexed.

The NPCI site rejects plain HTTP clients (403), so requests are made from
inside a normal, visible Google Chrome window. Keep the window open while the
script runs. If the site denies access, the script stops.

Setup:
    python3 -m venv .venv
    .venv/bin/pip install playwright
    # Google Chrome must be installed.

Run:
    .venv/bin/python download_npci_circulars.py --check   # report only
    .venv/bin/python download_npci_circulars.py           # download
"""

import argparse
import base64
import csv
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlencode, urlsplit

PlaywrightError = None
sync_playwright = None

BASE_URL = "https://www.npci.org.in"
ROOT = Path(__file__).resolve().parent
CIRCULARS_DIR = ROOT / "circulars"
TEST_DIR = ROOT / "test_files"
TEST_FILE_COUNT = 5
UPDATES_DIR = ROOT / "updates"
PRODUCTS = ("upi", "rupay")
FIELDS = ["id", "product", "status", "year", "year_label", "title", "file", "url", "downloaded_at"]

PAGE_SIZE = 10          # same page size the website uses
DELAY_MS = 1500         # pause between requests, to go easy on the server
RETRY_WAITS_MS = (10_000, 30_000, 90_000)  # back off when a request fails
MAX_LIST_FAILURES = 3   # stop after this many year lists fail in a row

# Runs in the page, so each request is an ordinary same-origin browser request.
FETCH_JS = """
async (url) => {
    const res = await fetch(url, {signal: AbortSignal.timeout(90000)});
    const blob = await res.blob();
    const data = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(',')[1] || '');
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(blob);
    });
    return {status: res.status, data};
}
"""


class AccessDenied(Exception):
    pass


def fetch(page, url):
    """Return the response body as bytes, retrying temporary failures."""
    error = None
    for wait in (DELAY_MS, *RETRY_WAITS_MS):
        if error:
            print(f"    {error}; retrying in {wait // 1000}s")
        page.wait_for_timeout(wait)
        try:
            result = page.evaluate(FETCH_JS, url)
        except PlaywrightError as exc:
            error = str(exc).splitlines()[0]
            continue
        if result["status"] in (403, 429):
            raise AccessDenied(f"HTTP {result['status']} for {url}")
        if result["status"] == 200:
            return base64.b64decode(result["data"])
        error = f"HTTP {result['status']}"
    raise RuntimeError(error)


def fetch_json(page, path, **params):
    return json.loads(fetch(page, f"{path}?{urlencode(params)}"))


def get_tabs(page, product):
    """Read the tabs and their years (recent and archived) from the site."""
    config = fetch_json(page, f"/api/circulars-and-notifications-page/{product}", locale="en")
    tabs = []
    for tab in config["data"][0]["tabDetails"]:
        key = tab.get("tabKey")  # None for the main "Circulars" tab
        years = {
            int(item["year"])
            for field in ("years", "yearsForArchive")
            for item in tab.get(field) or []
        }
        folder = key.removeprefix(f"{product}-") if key else "current"
        tabs.append((folder, key, sorted(years, reverse=True)))
    return tabs


def list_circulars(page, tab_key, year, product):
    """Return every circular for one tab and year, following pagination."""
    records = []
    page_num = 1
    while True:
        params = dict(pageNum=page_num, year=year, sort="desc", size=PAGE_SIZE)
        if tab_key:
            params.update(tab=tab_key, isDefaultTab="false")
        body = fetch_json(page, f"/api/circulars/{product}", locale="en", **params)

        if body.get("status") == 404:  # the API's answer for "no data"
            break
        if body.get("status") != 200:
            raise RuntimeError(f"API error: {body.get('message')}")

        files = body["data"]["files"]
        records.extend(files)
        total = body["data"]["totalCount"]
        if not files or len(records) >= total:
            break
        page_num += 1

    if records and len(records) != total:
        print(f"  WARNING: {year}: expected {total} records, got {len(records)}")
    return records


def make_filename(record, media_path):
    """Readable name from the title; the record ID keeps it unique."""
    title = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " - ", record["fileName"])
    title = re.sub(r"\s+", " ", title).strip(" .-")
    # macOS limits filenames to 255 bytes.
    title = title.encode()[:180].decode(errors="ignore").rstrip(" .-")
    suffix = Path(unquote(media_path)).suffix.lower() or ".pdf"
    return f"{title}_{record['id']}{suffix}"


def download(page, url, destination):
    content = fetch(page, url)
    if not content:
        raise RuntimeError("empty file")
    if destination.suffix == ".pdf" and b"%PDF-" not in content[:1024]:
        raise RuntimeError("response is not a PDF")
    # Write to a temporary file first so an interrupted run leaves no partial file.
    partial = destination.with_name(destination.stem[:40] + ".part")
    partial.write_bytes(content)
    partial.replace(destination)


def manifest_path():
    return CIRCULARS_DIR / "manifest.csv"


def load_manifest():
    """Return {id: row}. Also reads the older manifest, which had one row per tab."""
    if not manifest_path().exists():
        return {}
    with open(manifest_path(), newline="", encoding="utf-8") as f:
        old_rows = list(csv.DictReader(f))
    rank = {"current": 0, "consolidated": 1, "withdrawn": 2}
    manifest = {}
    # Where an ID has several rows, the most specific status wins.
    for row in sorted(old_rows, key=lambda r: rank.get(r.get("status") or r.get("category"), 0)):
        row["status"] = row.get("status") or row.get("category")
        row["product"] = row.get("product") or "upi"  # older manifests were UPI-only
        manifest[str(row["id"])] = {field: row.get(field) or "" for field in FIELDS}
    return manifest


def save_manifest(manifest):
    CIRCULARS_DIR.mkdir(parents=True, exist_ok=True)
    partial = manifest_path().with_suffix(".part")
    with open(partial, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(manifest.values())
    partial.replace(manifest_path())


def scan_site(page, product, failures):
    """Return {id: {tab: (year, record)}} and whether every list was read."""
    found = {}
    list_failures = 0  # in a row
    complete = True
    for folder, tab_key, years in get_tabs(page, product):
        for year in years:
            try:
                records = list_circulars(page, tab_key, year, product)
            except AccessDenied:
                raise
            except Exception as exc:
                complete = False
                failures.append(f"{folder} {year} (year list): {exc}")
                print(f"[{folder}] {year}: FAILED to get the list: {exc}")
                list_failures += 1
                if list_failures >= MAX_LIST_FAILURES:
                    print("The server keeps failing, so no more lists will be requested.")
                    return found, False
                continue
            list_failures = 0
            print(f"[{folder}] {year}: {len(records)} circulars")
            for record in records:
                found.setdefault(str(record["id"]), {})[folder] = (product, year, record)
    return found, complete


def file_url(media_path):
    if urlsplit(media_path).netloc:  # already a full URL
        return media_path
    return f"{BASE_URL}{quote(media_path, safe='/%')}"


def sync(page, manifest, found, complete, check_only, failures, updates):
    """Download new and revised circulars. Return the paths downloaded."""
    downloaded = []
    for record_id, tabs in found.items():
        status = next(t for t in ("withdrawn", "consolidated", "current", *tabs)
                      if t in tabs)
        product, year, record = tabs[status]
        old = manifest.get(record_id)
        # With a list missing, a record may only look like it lost its status.
        if old and not complete and status == "current":
            status = old["status"]
        title = record.get("fileName", "")
        try:
            media_path = record["media"]["url"]
            url = file_url(media_path)
            old_file = ROOT / old["file"] if old else None
            have_file = bool(old_file and old_file.is_file())
            revised = bool(old and old["url"] != url)

            if have_file and not revised:
                path = old_file
                downloaded_at = old["downloaded_at"]
                if old["status"] != status:
                    print(f"  STATUS {old['status']} -> {status}: {title}")
            else:
                path = CIRCULARS_DIR / product / status / make_filename(record, media_path)
                if revised:  # new name, so the earlier version is kept
                    tag = hashlib.sha256(url.encode()).hexdigest()[:8]
                    path = path.with_name(f"{path.stem}_rev{tag}{path.suffix}")
                label = "REVISED" if revised else "MISSING FILE" if old else "NEW"
                if check_only:
                    print(f"  {label} [{status}] {title}")
                    downloaded.append(path)
                    continue
                downloaded_at = datetime.now().isoformat(timespec="seconds")
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    download(page, url, path)
                    downloaded.append(path)
                    # Copied right away, so a run that stops early keeps them.
                    updates.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, updates / path.name)
                    print(f"  {label} [{status}] {path.name}")

            if not check_only:
                manifest[record_id] = dict(zip(FIELDS, [
                    record_id, product, status, year, record.get("yearLabel"), title,
                    str(path.relative_to(ROOT)), url, downloaded_at]))
                save_manifest(manifest)  # saved as we go, so a crash loses nothing
        except AccessDenied:
            raise
        except Exception as exc:
            failures.append(f"{title}: {exc}")
            print(f"  FAILED {title}: {exc}")
    return downloaded


def fill_test_files(manifest):
    """Top test_files/ up to 5 PDFs. Does nothing once it has 5."""
    TEST_DIR.mkdir(exist_ok=True)
    needed = TEST_FILE_COUNT - len(list(TEST_DIR.glob("*.pdf")))
    for row in manifest.values():
        if needed <= 0:
            break
        source = ROOT / row["file"]
        target = TEST_DIR / source.name
        if source.suffix == ".pdf" and source.is_file() and not target.exists():
            shutil.copy2(source, target)
            needed -= 1


def run(page, check_only=False, products=PRODUCTS):
    manifest = load_manifest()
    print(f"Circulars already recorded: {len(manifest)}")
    failures = []
    found = {}
    complete = True
    for product in products:
        page_url = f"{BASE_URL}/circulars/{product}"
        response = page.goto(page_url, wait_until="domcontentloaded", timeout=90000)
        if response and response.status in (403, 429):
            raise AccessDenied(f"HTTP {response.status} for {page_url}")
        page.wait_for_timeout(8000)  # let the site finish loading
        category_found, category_complete = scan_site(page, product, failures)
        for record_id, tabs in category_found.items():
            found.setdefault(record_id, {}).update(tabs)
        complete = complete and category_complete
    updates = UPDATES_DIR / datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
    downloaded = sync(page, manifest, found, complete, check_only, failures, updates)

    if check_only:
        print(f"\nWould download: {len(downloaded)} (nothing was changed)")
    else:
        fill_test_files(manifest)
        print(f"\nDownloaded this run: {len(downloaded)}")
        if downloaded:
            folder = updates.relative_to(ROOT)
            print(f"Copies of them are in: {folder}")
            print("To update the RAG index:  python batch_index.py")
        print(f"Total circulars recorded: {len(manifest)}")
    print(f"Circulars found on the site: {len(found)}"
          + ("" if complete else " (INCOMPLETE: some lists failed)"))
    print(f"Failed: {len(failures)}")
    for failure in failures:
        print("  ", failure)
    return 1 if failures else 0


def main():
    global PlaywrightError, sync_playwright
    parser = argparse.ArgumentParser(description="Download new NPCI UPI and RuPay circulars.")
    parser.add_argument("--check", action="store_true",
                        help="only report what is new; download and change nothing")
    parser.add_argument("--product", choices=PRODUCTS, action="append", dest="products",
                        help="product to sync; repeat as needed (default: UPI and RuPay)")
    args = parser.parse_args()
    try:
        from playwright.sync_api import Error, sync_playwright as playwright_factory
    except ImportError:
        print('Playwright is required. Install it with: pip install -e ".[download]"')
        return 2
    PlaywrightError, sync_playwright = Error, playwright_factory
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=False)
        try:
            return run(browser.new_page(), args.check, tuple(args.products or PRODUCTS))
        except AccessDenied as exc:
            print(f"The site denied access, so the script stopped: {exc}")
            print("Files downloaded before this are saved and recorded.")
            return 2
        finally:
            browser.close()


if __name__ == "__main__":
    # A Windows console or pipe may use cp1252, which cannot print "₹".
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
