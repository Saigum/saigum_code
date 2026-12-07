# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:30:14.652Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/tar_deg_mean.py on gnode071; history replayed in order: Write@2026-10-10T11:30:14.652Z; python-patch@2026-10-10T11:35:37.524Z; may differ from final version if later edited outside the transcripts. VERIFIED line-for-line against the gnode071 listing printed in Codex session ~/.codex/sessions/2026/10/16/rollout-2026-10-16T22-08-02-*.jsonl
"""Mean-based DEG for TAR from saved predicted deltas (fast_retrieval_lab_20260928/preds/tar_base).

Cells are regenerated exactly as in tar_missing_metrics_20261010/tar_extra_metrics.py
(same scope, condition set, seeds, generator), then scored with deg_mean.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs/tar_missing_metrics_20261010")
import tar_extra_metrics as T  # noqa: E402  (sets up paths, relabelled norman h5ad)
import deg_mean  # noqa: E402

FE, TX, LAB, REPO = T.FE, T.TX, T.LAB, T.REPO
OUT = HERE.parent / "out/tar"


def txpert_fold(ds, fold, full_adata, gen):
    z = np.load(LAB / "preds/tar_base" / f"{ds}_fold{fold}.npz", allow_pickle=True)
    delta = dict(zip([str(c) for c in z["test_all_conds"]], z["test_all_delta"]))
    split_json = REPO / f"benchmark_runs/retrieval_otgenepert_task_benchmark/splits/{ds}/fold_{fold}.json"
    n_vars = next(iter(delta.values())).shape[0]
    eval_adata, _ = TX.align_feature_space(full_adata, n_vars, ds)
    test_adata = TX.build_test_adata(eval_adata, split_json)
    cond2de = TX.build_condition_to_de_idx(test_adata)
    held = TX.condition_set_from_split(split_json)
    conds = sorted(c for c in delta if c in held and TX.valid_de_gene_indices(cond2de.get(c, []), test_adata.n_vars).size == 20)
    obs = test_adata.obs["condition"].astype(str).to_numpy()
    ctrl_x = T.dense(test_adata.X[obs == "ctrl"])
    ctrl_mu = ctrl_x.mean(0)
    np.random.seed(fold)
    torch.manual_seed(fold)
    means = {}
    for c in conds:
        if gen == "mean":  # deterministic ctrl mean + delta, as the table's TAR txpert-scope column
            means[c] = ctrl_mu + delta[c]
            continue
        n = int((obs == c).sum())
        means[c] = FE.generate(ctrl_x[FE.sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen).mean(0)
    return means, ctrl_mu, deg_mean.truth_sets(test_adata), test_adata.n_vars


def native_fold(ds, fold, adata, gene_embs_map, gen):
    from datasets import PerturbationDataset
    sp = json.load(open(T.NORMAN_ROOT / "tar_splits" / ds / f"fold_{fold}.json"))
    test_adata = adata[adata.obs["condition"].isin(sp["test_conds"])]
    test_dataset = PerturbationDataset(adata_object=test_adata)
    tef = FE._filter_conditions_with_embeddings(FE._ensure_gene_name_column(test_adata), gene_embs_map)
    obs = tef.obs["condition"].astype(str).to_numpy()
    ctrl_x = T.dense(tef.X[obs == "ctrl"])
    ctrl_mu = ctrl_x.mean(0)
    pert_names = [c for c in tef.obs["condition"].astype(str).unique() if c != "ctrl"]
    z = np.load(LAB / "preds/tar_base" / f"{ds}_fold{fold}.npz", allow_pickle=True)
    delta = dict(zip([str(c) for c in z["test_conds"]], z["test_delta"]))
    np.random.seed(0)
    torch.manual_seed(0)
    means = {}
    for c in pert_names:
        if test_dataset.gene2num.get(c.split("+")[0]) is None or c not in delta:
            continue
        n = int((obs == c).sum())
        means[c] = FE.generate(ctrl_x[FE.sample_indices(len(ctrl_x), n)], delta[c], ctrl_mu, gen).mean(0)
    return means, ctrl_mu, deg_mean.truth_sets(tef), tef.n_vars


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--gen", default="shrink0.3")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.dataset == "norman":
        adata = FE.perform_qc_log_data(T.sc.read_h5ad(T.build_cache.H5AD["norman"]))
        embs = FE._load_llm_embeddings(REPO / "ot-gene-pert")
        run = lambda f: native_fold("norman", f, adata, embs, a.gen)
    else:
        full = T.ad.read_h5ad(REPO / "datasets" / a.dataset / a.dataset / "perturb_processed_embeddings.h5ad")
        run = lambda f: txpert_fold(a.dataset, f, full, a.gen)
    for fold in [int(f) for f in a.folds.split(",")]:
        means, ctrl_mu, truth, n_vars = run(fold)
        agg, per = deg_mean.score_conditions(means, ctrl_mu, truth, n_vars)
        res = {**agg, "n_conditions": len(means), "generator": a.gen,
               "scope": "native" if a.dataset == "norman" else "txpert_convention", "per_condition": per}
        json.dump(res, open(OUT / f"{a.dataset}_fold{fold}_{a.gen}.json", "w"), indent=1)
        print("TARDEG", a.dataset, fold, {k: round(v, 4) for k, v in agg.items() if isinstance(v, float)}, "n", len(means), flush=True)


if __name__ == "__main__":
    main()
