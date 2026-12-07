import json,glob,os,sys,pickle
out=[]
files=sorted(glob.glob('/home2/saigum/.codex/sessions/**/*.jsonl',recursive=True))
targets=('infer_entmax_deg_metrics.py','finnish_model.py','entmax_deg_metrics.py','orchestrate_entmax_deg_inference.py','run_entmax_deg_inference.sbatch')
for f in files:
    cwd=None
    for i,l in enumerate(open(f)):
        try:d=json.loads(l)
        except: continue
        p=d.get('payload',{}) if isinstance(d.get('payload'),dict) else {}
        if d.get('type')=='session_meta': cwd=p.get('cwd')
        if p.get('type')=='patch_apply_end':
            for path,ch in (p.get('changes') or {}).items():
                if os.path.basename(path) in targets:
                    out.append(dict(ts=d['timestamp'],session=os.path.basename(f),line=i+1,cwd=cwd,path=path,success=p.get('success'),ch=ch))
out.sort(key=lambda x:x['ts'])
pickle.dump(out,open(sys.argv[1],'wb'))
for o in out:
    ch=o['ch']; print(o['ts'],o['session'][8:27],o['line'],o['success'],ch.get('type'),o['path'], len(ch.get('unified_diff') or ch.get('content') or ''))
