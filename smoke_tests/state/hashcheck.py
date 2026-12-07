"""Smoke helper: for every /scratch/saigum_code file in an imports.tsv (plus extra paths given),
compare sha256(file) with PROVENANCE.tsv's sha256 and with sha256 of the original src (if it exists)."""
import hashlib, os, sys
CODE = "/scratch/saigum_code/"
prov = {}
for line in open(CODE + "provenance/PROVENANCE.tsv"):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 3:
        prov[p[0]] = (p[1], p[2])
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
files = set()
for f in sys.argv[2:]:
    files.add(os.path.realpath(f))
for line in open(sys.argv[1]):
    f = line.rstrip("\n").split("\t")[-1]
    if f.startswith(CODE + "src/") or f.startswith(CODE + "experiments/") or f.startswith(CODE + "recovered/"):
        files.add(f)
print("file\tin_provenance\tsha_matches_recorded\toriginal_src\toriginal_exists\tsha_matches_original_now")
for f in sorted(files):
    if not os.path.isfile(f): continue  # torch.classes/torch.ops pseudo-modules
    rel = f[len(CODE):]
    h = sha(f)
    if rel not in prov:
        print(f"{rel}\tNO\t-\t-\t-\t-"); continue
    src, rec = prov[rel]
    ex = os.path.exists(src)
    print(f"{rel}\tyes\t{'yes' if h == rec else 'NO'}\t{src}\t{'yes' if ex else 'no'}\t{('yes' if sha(src) == h else 'NO') if ex else '-'}")
