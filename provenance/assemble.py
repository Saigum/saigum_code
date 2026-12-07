"""Copy manifest entries into /scratch/saigum_code, code/config/small-metrics only.

usage: assemble.py DEST manifest.tsv [...]   (later manifests win on dest conflicts)
Writes DEST/PROVENANCE.tsv (dest, src, sha256, bytes, kind, note) and DEST/SKIPPED.tsv.
"""
import csv, hashlib, os, shutil, sys

CODE_EXT = {'.py', '.sh', '.sbatch', '.slurm', '.yaml', '.yml', '.toml', '.cfg', '.ini',
            '.md', '.txt', '.rst', '.tex', '.r', '.R', '.ipynb', '.json', '.jsonl', '.csv', '.tsv',
            '.in', '.lock', '.gitignore', '.orig_gnode071', '.bak', '.log', '.out', '.err'}
CODE_NAMES = {'Makefile', 'Dockerfile', 'LICENSE', 'README', 'requirements.txt', 'setup.py', 'pyproject.toml'}
SKIP_DIRS = {'__pycache__', '.git', 'wandb', 'numba_cache', 'matplotlib', '.ipynb_checkpoints',
             'node_modules', '.pytest_cache', 'lightning_logs', 'checkpoints', 'predictions', '.cache'}
DATA_EXT = {'.h5ad', '.h5', '.hdf5', '.ckpt', '.pt', '.pth', '.pkl', '.pickle', '.npz', '.npy',
            '.zip', '.tar', '.gz', '.bz2', '.xz', '.mtx', '.loom', '.safetensors', '.bin', '.parquet',
            '.feather', '.arrow', '.pdf', '.png', '.jpg', '.svg', '.mp4', '.nbi', '.nbc', '.pyc'}
CODE_MAX = 2_000_000      # .py/.sh/... larger than this is suspicious
DATA_MAX = 5_000_000      # json/csv/log/etc.
SRC_LIKE = {'.py', '.sh', '.sbatch', '.slurm', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.md', '.rst', '.tex', '.r', '.R'}

def ext(p):
    b = os.path.basename(p)
    if '.' not in b: return ''
    return '.' + b.rsplit('.', 1)[1]

def keep(path):
    b = os.path.basename(path); e = ext(path)
    if e in {'.pkl','.pickle'} and '/splits/' in path and os.path.getsize(path) < 1_000_000: return True, ''
    if e in DATA_EXT: return False, 'data-ext'
    if not (e in CODE_EXT or b in CODE_NAMES): return False, 'ext'
    try: sz = os.path.getsize(path)
    except OSError: return False, 'unreadable'
    lim = CODE_MAX if e in SRC_LIKE else DATA_MAX
    if e == '.ipynb': lim = DATA_MAX
    if sz > lim: return False, f'size {sz}'
    return True, ''

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''): h.update(ch)
    return h.hexdigest()

def main():
    dest = sys.argv[1]; rows = {}; skipped = []
    for man in sys.argv[2:]:
        group = os.path.basename(man).rsplit('.', 1)[0]
        with open(man) as f:
            for r in csv.DictReader(f, delimiter='\t'):
                src = (r.get('src_path') or '').strip(); rel = (r.get('dest_relpath') or '').strip().lstrip('/')
                if not src or not rel or src.startswith('#'): continue
                kind = r.get('kind', ''); note = r.get('note', '')
                if not os.path.exists(src):
                    skipped.append((src, rel, 'missing', group)); continue
                if os.path.isdir(src):
                    for root, dirs, files in os.walk(src, followlinks=False):
                        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith('wandb')]
                        for fn in files:
                            p = os.path.join(root, fn)
                            if os.path.islink(p) and not os.path.exists(p): continue
                            ok, why = keep(os.path.realpath(p))
                            sub = os.path.join(rel, os.path.relpath(p, src))
                            if ok: rows[sub] = (os.path.realpath(p), kind, note, group)
                            else: skipped.append((p, sub, why, group))
                else:
                    ok, why = keep(os.path.realpath(src))
                    if ok or kind == 'recovered' or r.get('force') == '1':
                        rows[rel] = (os.path.realpath(src), kind, note, group)
                    else: skipped.append((src, rel, why, group))
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, 'PROVENANCE.tsv'), 'w') as out:
        out.write('dest\tsrc\tsha256\tbytes\tkind\tgroup\tnote\n')
        for rel in sorted(rows):
            src, kind, note, group = rows[rel]
            d = os.path.join(dest, rel); os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(src, d)
            out.write(f'{rel}\t{src}\t{sha(d)}\t{os.path.getsize(d)}\t{kind}\t{group}\t{note}\n')
    with open(os.path.join(dest, 'SKIPPED.tsv'), 'w') as out:
        out.write('src\tdest\treason\tgroup\n')
        for s in skipped: out.write('\t'.join(map(str, s)) + '\n')
    print(f'copied {len(rows)} files; skipped {len(skipped)}')

if __name__ == '__main__': main()
