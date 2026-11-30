"""
Turn faces.db into the encrypted, static search index used by the website.

    python build_site.py --db faces.db --out ../site --code <access code>

Output (all encrypted with a key derived from the access code):
  site/data/salt.json        PBKDF2 salt (not secret)
  site/data/meta.bin         photo list, cluster centroids, settings
  site/data/cells/<n>.bin    face fingerprints, split into clusters so a phone only
                             downloads the few clusters closest to the selfie
"""
import argparse
import base64
import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

PBKDF2_ITERS = 200_000
EVENT_ORDER = ["Engagement", "Jaago", "Mehandi", "Wedding", "Reception"]


def derive_key(code: str, salt: bytes) -> bytes:
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=PBKDF2_ITERS)
    return kdf.derive(code.strip().lower().encode())


def encrypt(key: bytes, data: bytes) -> bytes:
    iv = os.urandom(12)
    return iv + AESGCM(key).encrypt(iv, data, None)


def kmeans(x, k, iters=25, seed=0):
    """Spherical k-means on L2-normalized vectors."""
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(x @ c.T, axis=1)
        for j in range(k):
            m = x[a == j]
            c[j] = m.sum(0) if len(m) else x[rng.integers(len(x))]
        c /= np.linalg.norm(c, axis=1, keepdims=True)
    return c, np.argmax(x @ c.T, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="faces.db")
    ap.add_argument("--out", default="../site")
    ap.add_argument("--code", required=True)
    ap.add_argument("--threshold", type=float, default=0.48)
    ap.add_argument("--maybe", type=float, default=0.37, help="weaker matches shown as 'Might be you'")
    a = ap.parse_args()

    db = sqlite3.connect(a.db)
    files = db.execute("""SELECT f.id, f.name, f.folder FROM files f JOIN photos p ON p.id=f.id""").fetchall()
    event_rank = lambda folder: (EVENT_ORDER.index(folder.split("/")[0])
                                 if folder.split("/")[0] in EVENT_ORDER else 99)
    files.sort(key=lambda r: (event_rank(r[2]), r[2], r[1]))
    pidx = {r[0]: i for i, r in enumerate(files)}

    rows = db.execute("SELECT photo_id, embedding FROM faces").fetchall()
    rows = [r for r in rows if r[0] in pidx]
    emb = np.frombuffer(b"".join(r[1] for r in rows), np.float16).reshape(-1, 512).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    photo_of = np.array([pidx[r[0]] for r in rows], np.uint32)
    print(f"{len(files)} photos, {len(emb)} faces")

    nlist = int(np.clip(len(emb) // 300, 1, 256))
    cent, assign = kmeans(emb, nlist)
    scale = float(np.abs(emb).max()) / 127.0
    q = np.clip(np.round(emb / scale), -127, 127).astype(np.int8)

    salt = os.urandom(16)
    key = derive_key(a.code, salt)
    out = Path(a.out) / "data"
    if out.exists():
        shutil.rmtree(out)
    (out / "cells").mkdir(parents=True)

    sizes = []
    for j in range(nlist):
        sel = np.nonzero(assign == j)[0]
        blob = (np.uint32(len(sel)).tobytes() + photo_of[sel].tobytes() + q[sel].tobytes())
        (out / "cells" / f"{j}.bin").write_bytes(encrypt(key, blob))
        sizes.append(len(sel))

    meta = {
        "v": 1, "threshold": a.threshold, "maybe": a.maybe, "nlist": nlist, "nprobe": min(nlist, 20),
        "scale": scale, "photos": files,
        "centroids": base64.b64encode(cent.astype(np.float32).tobytes()).decode(),
    }
    (out / "meta.bin").write_bytes(encrypt(key, json.dumps(meta, separators=(",", ":")).encode()))
    (out / "salt.json").write_text(json.dumps({"salt": base64.b64encode(salt).decode(),
                                               "iterations": PBKDF2_ITERS}))
    print(f"{nlist} clusters (median {int(np.median(sizes))} faces each) written to {out}")


if __name__ == "__main__":
    main()
