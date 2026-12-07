# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:34:21.198Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/tar_mean_metrics.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:34:21.198Z; may differ from final version if later edited outside the transcripts. VERIFIED line-for-line against the gnode071 listing printed in Codex session 2026-10-16
"""TAR TxPert-convention metrics from deterministic predicted means (ctrl mean + delta), no cell sampling.
Used to check which construction the table's existing TAR column used, and to add PCC consistently."""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/scratch/saigum/DistributedscNOT/benchmark_runs/tar_missing_metrics_20261010")
import tar_extra_metrics as T
TX, LAB, REPO = T.TX, T.LAB, T.REPO
out = {}
for ds in sys.argv[1:]:
    full = T.ad.read_h5ad(REPO / "datasets" / ds / ds / "perturb_processed_embeddings.h5ad")
    for fold in range(5):
        z = np.load(LAB / "preds/tar_base" / f"{ds}_fold{fold}.npz", allow_pickle=True)
        delta = dict(zip([str(c) for c in z["test_all_conds"]], z["test_all_delta"]))
        sj = REPO / f"benchmark_runs/retrieval_otgenepert_task_benchmark/splits/{ds}/fold_{fold}.json"
        ev, _ = TX.align_feature_space(full, next(iter(delta.values())).shape[0], ds)
        ta = TX.build_test_adata(ev, sj); c2d = TX.build_condition_to_de_idx(ta); held = TX.condition_set_from_split(sj)
        conds = sorted(c for c in delta if c in held and TX.valid_de_gene_indices(c2d.get(c, []), ta.n_vars).size == 20)
        obs = ta.obs["condition"].astype(str).to_numpy(); mu = T.dense(ta.X[obs == "ctrl"]).mean(0)
        preds = {i: [torch.from_numpy((mu + delta[c]).astype(np.float32))] for i, c in enumerate(conds)}; i2p = dict(enumerate(conds))
        mse = TX.mean_aggregated_pseudobulk_mse_exact(preds, ta, c2d, i2p); fl = TX.sign_flip_exact(preds, ta, c2d, i2p)
        pc = TX.pseudobulk_pearson_exact(preds, ta, i2p, c2d); dp = TX.pseudobulk_delta_pearson_exact(preds, ta, i2p, c2d)
        r = {"test/mse": mse["pertwide_mse"], "test/de_mse": mse["pertwide_demse"], "test/pseudo_bulked_pcc": pc["pcc_mean_gears"],
             "test/pseudo_bulked_pcc_de": pc["pcc_mean_gears_de"], "test/pseudo_bulked_delta_pcc": dp["pcc_delta_mean"],
             "test/pseudo_bulked_delta_pcc_de": dp["pcc_delta_mean_de"], "test/signflip_percentage": fl["pertwide_flip_all"],
             "test/singflip_percentage_de": fl["pertwide_flip_de"], "n": len(conds)}
        out[f"{ds}_fold{fold}"] = r
        print(ds, fold, {k: round(v, 5) for k, v in r.items()}, flush=True)
json.dump(out, open(f"/scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/out/tar/tar_mean_metrics_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
