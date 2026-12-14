"""Download the three UCI datasets (about 300 MB, CC BY 4.0) into <work dir>/raw and check each SHA-256 (data/SOURCES.md).
Usage: python code/download_data.py <work dir>      files that are already there and correct are kept"""
import hashlib, os, sys, urllib.request
U = "https://archive.ics.uci.edu/static/public/"
FILES = {
    "ai4i2020.zip": ("601/ai4i+2020+predictive+maintenance+dataset.zip", "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252"),
    "hydraulic.zip": ("447/condition+monitoring+of+hydraulic+systems.zip", "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"),
    "metropt3.zip": ("791/metropt+3+dataset.zip", "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"),
}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
raw = os.path.join(sys.argv[1], "raw"); os.makedirs(raw, exist_ok=True); bad = []
for name, (url, want) in FILES.items():
    p = os.path.join(raw, name)
    if not (os.path.exists(p) and sha(p) == want): print("downloading", name, flush=True); urllib.request.urlretrieve(U + url, p)
    ok = sha(p) == want; print(name, "SHA-256 OK" if ok else "SHA-256 MISMATCH"); bad += [] if ok else [name]
sys.exit(f"do not continue, wrong file: {bad}" if bad else 0)
