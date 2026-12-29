"""Download every object under a public GCS prefix (resumable, size + md5 checked)."""
import base64, hashlib, json, os, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
bucket, prefix, out = sys.argv[1:4]
api = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?prefix={urllib.parse.quote(prefix)}&fields=items(name,size,md5Hash)&maxResults=1000"
items = json.load(urllib.request.urlopen(api))["items"]
def get(it):
    rel = it["name"][len(prefix):].lstrip("/")
    if not rel or it["name"].endswith("/"): return
    p = os.path.join(out, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
    size = int(it["size"])
    if not (os.path.exists(p) and os.path.getsize(p) == size):
        have = os.path.getsize(p) if os.path.exists(p) else 0
        if have > size: os.remove(p); have = 0
        req = urllib.request.Request(f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(it['name'])}", headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req) as r, open(p, "ab" if have else "wb") as f:
            while (c := r.read(1 << 22)): f.write(c)
    ok = "nomd5"
    if it.get("md5Hash"):
        h = hashlib.md5()
        with open(p, "rb") as f:
            while (c := f.read(1 << 22)): h.update(c)
        ok = "ok" if base64.b64encode(h.digest()).decode() == it["md5Hash"] else "BAD"
    print(ok, os.path.getsize(p), size, rel, flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(get, items))
print("DONE", len(items), flush=True)
