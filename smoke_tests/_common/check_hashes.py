"""Given a run.log with 'TRACE name -> path' lines (or paths as args), check every file under
/scratch/saigum_code against provenance/PROVENANCE.tsv: current sha256 == recorded sha256, and
== sha256 of the original src (if it still exists). Prints a markdown table."""
import csv, hashlib, os, re, sys
SC = "/scratch/saigum_code"
prov = {}
with open(f"{SC}/provenance/PROVENANCE.tsv") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        prov[r["dest"]] = r
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
paths = []
for a in sys.argv[1:]:
    if a.endswith(".log"):
        for line in open(a, errors="replace"):
            m = re.match(r"TRACE (\S+) -> (\S+)", line)
            if m: paths.append(m.group(2))
    else:
        paths.append(os.path.realpath(a))
seen = set()
print("| file executed/imported | sha256 (12) | == PROVENANCE? | original src | src exists? | == src? |")
print("|---|---|---|---|---|---|")
for p in paths:
    if p in seen or not p.startswith(SC + "/") or "/smoke_tests/" in p or not os.path.isfile(p): continue
    seen.add(p)
    rel = os.path.relpath(p, SC); h = sha(p); r = prov.get(rel)
    if r is None:
        print(f"| {rel} | {h[:12]} | NOT IN PROVENANCE | - | - | - |"); continue
    src = r["src"]; ex = os.path.exists(src)
    print(f"| {rel} | {h[:12]} | {'yes' if h == r['sha256'] else 'NO'} | {src} | {'yes' if ex else 'no'} | {('yes' if sha(src) == h else 'NO') if ex else 'n/a'} |")
