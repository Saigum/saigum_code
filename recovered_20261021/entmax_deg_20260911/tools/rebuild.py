import pickle,subprocess,sys,os,hashlib,shutil
P=pickle.load(open('patches.pkl','rb'))
def sel(name, t0, t1, root='/scratch/saigum/DistributedscNOT/'):
    out=[]; seen=set()
    for o in P:
        if not o['path'].startswith(root) or os.path.basename(o['path'])!=name: continue
        if not (t0 <= o['ts'] <= t1): continue
        d=o['ch'].get('unified_diff') or o['ch'].get('content') or ''
        key=(o['ts'],d)
        if key in seen: continue
        seen.add(key); out.append(o)
    return out
def apply(path, diff, reverse=False):
    pf=path+'.diff'
    open(pf,'w').write('--- a\n+++ b\n'+diff)
    r=subprocess.run(['patch','-s','--no-backup-if-mismatch','-F0','-r','-',*(['-R'] if reverse else []),path,pf],capture_output=True,text=True)
    os.remove(pf)
    return r.returncode, (r.stdout+r.stderr).strip()
def sha(p): return hashlib.sha256(open(p,'rb').read()).hexdigest()[:8]
