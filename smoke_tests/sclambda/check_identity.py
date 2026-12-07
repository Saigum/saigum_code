"""Code identity check: for each executed file (absolute path under /scratch/saigum_code), look it up in
provenance/PROVENANCE.tsv, hash the file and the original src (if it still exists) and print a markdown table.
Usage: python check_identity.py <log_or_list> [...]   (reads 'TRACE name -> path' lines or bare paths)"""
import csv, hashlib, os, re, sys
ROOT = "/scratch/saigum_code/"
prov = {}
with open(ROOT + "provenance/PROVENANCE.tsv") as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        prov[row["dest"]] = row
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
paths = []
for arg in sys.argv[1:]:
    for line in open(arg):
        m = re.search(r"(/\S+\.py)\s*$", line.strip())
        if m and m.group(1).startswith(ROOT) and "/smoke_tests/" not in m.group(1):
            p = os.path.realpath(m.group(1))
            if p not in paths:
                paths.append(p)
print("| file executed/imported | sha256 (12) | in PROVENANCE | == recorded | original src | src exists | src sha == |")
print("|---|---|---|---|---|---|---|")
for p in sorted(paths):
    rel = p[len(ROOT):]
    h = sha(p)
    r = prov.get(rel)
    if r is None:
        print(f"| {rel} | {h[:12]} | NO | - | - | - | - |"); continue
    src = r["src"]; ex = os.path.exists(src)
    sm = (sha(src) == h) if ex else "n/a"
    print(f"| {rel} | {h[:12]} | yes | {h == r['sha256']} | {src} | {ex} | {sm} |")
