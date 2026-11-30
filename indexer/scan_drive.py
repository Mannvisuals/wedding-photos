"""
Scan a *link-shared* Google Drive folder and record every face.

    python scan_drive.py <folder_id> --db faces.db

Uses Drive's public folder listing + 1600px previews (no Google login needed,
~0.5 MB per photo instead of the 20 MB original). Resumable.
"""
import argparse
import html
import re
import sqlite3
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from facecore import detect_faces, load_image  # noqa: E402

LIST_URL = "https://drive.google.com/embeddedfolderview?id={}"
THUMB_URL = "https://drive.google.com/thumbnail?id={}&sz=s1600"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff")
ENTRY_RE = re.compile(
    r'<a href="https://drive\.google\.com/(file/d|drive/folders)/([\w-]+)[^"]*".*?'
    r'flip-entry-title">([^<]*)<', re.S)

local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
    return local.s


def get(url, tries=6):
    for i in range(tries):
        try:
            r = session().get(url, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(min(60, 2 ** i))
    return None


def crawl(root_id):
    """Yield (file_id, name, folder_path) for every image under root_id."""
    stack = [(root_id, "")]
    while stack:
        fid, path = stack.pop()
        r = get(LIST_URL.format(fid))
        if r is None:
            print(f"  ! could not list folder {path or fid}", file=sys.stderr)
            continue
        for kind, eid, name in ENTRY_RE.findall(r.text):
            name = html.unescape(name)
            if kind == "drive/folders":
                stack.append((eid, f"{path}/{name}" if path else name))
            elif name.lower().endswith(IMAGE_EXTS):
                yield eid, name, path


def open_db(p):
    db = sqlite3.connect(p, check_same_thread=False)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS files(id TEXT PRIMARY KEY, name TEXT, folder TEXT);
    CREATE TABLE IF NOT EXISTS photos(id TEXT PRIMARY KEY, w INT, h INT, n_faces INT);
    CREATE TABLE IF NOT EXISTS faces(photo_id TEXT, score REAL, x1 REAL, y1 REAL, x2 REAL, y2 REAL, embedding BLOB);
    CREATE INDEX IF NOT EXISTS faces_photo ON faces(photo_id);
    CREATE TABLE IF NOT EXISTS failed(id TEXT PRIMARY KEY, error TEXT);
    """)
    return db


def fetch(fid):
    r = get(THUMB_URL.format(fid))
    if r is None or not r.headers.get("content-type", "").startswith("image/"):
        return fid, None, "download failed"
    try:
        return fid, load_image(r.content), None
    except Exception as e:
        return fid, None, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder_id")
    ap.add_argument("--db", default="faces.db")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--relist", action="store_true", help="re-crawl folders for new photos")
    ap.add_argument("--limit", type=int, default=0, help="only scan N photos (testing)")
    a = ap.parse_args()
    db = open_db(a.db)

    if a.relist or not db.execute("SELECT 1 FROM files LIMIT 1").fetchone():
        print("Listing folders…", flush=True)
        n = 0
        for fid, name, folder in crawl(a.folder_id):
            db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (fid, name, folder))
            n += 1
        db.commit()
        print(f"Found {n} photos", flush=True)

    todo = [r[0] for r in db.execute(
        "SELECT id FROM files WHERE id NOT IN (SELECT id FROM photos) "
        "AND id NOT IN (SELECT id FROM failed) ORDER BY folder, name")]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} photos to scan", flush=True)

    t0, done, nfaces = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as pool:
        window, it = deque(), iter(todo)
        for fid in it:
            window.append(pool.submit(fetch, fid))
            if len(window) < a.workers * 2:
                continue
            nfaces += handle(db, *window.popleft().result())
            done += 1
            if done % 100 == 0:
                db.commit()
                rate = done / (time.time() - t0)
                print(f"  {done}/{len(todo)}  {rate:.2f} photos/s  {nfaces} faces  "
                      f"~{(len(todo) - done) / rate / 60:.0f} min left", flush=True)
        while window:
            nfaces += handle(db, *window.popleft().result())
            done += 1
    db.commit()
    print(f"Finished: {done} photos, {nfaces} faces this run", flush=True)


def handle(db, fid, img, err):
    if img is None:
        db.execute("INSERT OR REPLACE INTO failed VALUES(?,?)", (fid, err))
        return 0
    faces = detect_faces(img)
    W, H = img.size
    db.execute("INSERT OR REPLACE INTO photos VALUES(?,?,?,?)", (fid, W, H, len(faces)))
    db.execute("DELETE FROM faces WHERE photo_id=?", (fid,))
    db.executemany("INSERT INTO faces VALUES(?,?,?,?,?,?,?)", [
        (fid, s, b[0] / W, b[1] / H, b[2] / W, b[3] / H, e.astype(np.float16).tobytes())
        for e, s, _, b in faces])
    return len(faces)


if __name__ == "__main__":
    main()
