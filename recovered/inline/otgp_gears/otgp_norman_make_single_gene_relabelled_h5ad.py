# INLINE heredoc from ~/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:28:37Z, run on gnode071 with cwd /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010; wrote otgenepert_norman_src/norman_xctrl_relabelled_single_gene_only.h5ad (the --h5ad used for OTGenePert Norman ckpt_infer.py)
import anndata as ad, scanpy as sc
src='/scratch/saigum/DistributedscNOT/benchmark_runs/c0_target_aligned_norman_newsplit_20261004/data/norman_xctrl_relabelled.h5ad'
a=ad.read_h5ad(src)
c=a.obs['condition'].astype(str)
keep=c.map(lambda s: s=='ctrl' or sum(p!='ctrl' for p in s.split('+'))==1).values
b=a[keep].copy()
print(b.shape, b.obs['condition'].nunique())
b.write_h5ad('otgenepert_norman_src/norman_xctrl_relabelled_single_gene_only.h5ad')
q=b.copy(); sc.pp.filter_genes(q,min_cells=3); sc.pp.filter_cells(q,min_genes=200); print('qc',q.shape)
