# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:19:30.344Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/ckpt_infer.py on gnode071; history replayed in order: Write@2026-10-10T11:19:30.344Z; Edit@2026-10-10T11:36:06.320Z; Edit@2026-10-10T11:36:14.433Z; Edit@2026-10-10T11:36:15.881Z; may differ from final version if later edited outside the transcripts. VERIFIED identical to /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs/missing_metrics_inference_20261010/scripts/ckpt_infer.py.orig_gnode071
"""Inference-only rescoring of saved main.py checkpoints + mean-based DEG.

Reuses fast_retrieval_lab_20260928/rescore_c0_txpert_convention.py's patches
(train_ot_gene_pert_model -> load checkpoint, prediction capture for all
held-out conditions). Nothing is trained and nothing outside --out is written.

Per fold it writes to <out>/<model>/<dataset>/fold_k/:
  ot_gene_pert_metrics.json      main.py native metrics from the reloaded checkpoint
  txpert_convention_metrics.json (scope=txpert only) TxPert-convention metrics
  pred_means.npz                 per-condition predicted means (all captured conditions)
  deg_mean_based.json            mean-based DEG for the scope's condition set
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = Path("/scratch/saigum/DistributedscNOT")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "benchmark_runs/fast_retrieval_lab_20260928"))

import anndata as ad  # noqa: E402

import rescore_c0_txpert_convention as R  # noqa: E402  (chdirs to REPO, imports main)
import deg_mean  # noqa: E402

TX = R.TX


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--config_pattern", required=True, help="with {fold}")
    p.add_argument("--ckpt_pattern", default=None, help="with {fold}; default <cfg output_dir>/ot_gene_pert_model.pth")
    p.add_argument("--split_pattern", default=None, help="override data.split_json_path, with {fold}")
    p.add_argument("--h5ad", default=None, help="override data.h5ad_path")
    p.add_argument("--scope", choices=["txpert", "native"], required=True)
    p.add_argument("--orig_metrics_pattern", default=None, help="reference metrics json for reproduction check, with {fold}")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if not Path(a.out).is_absolute():  # R chdirs to REPO on import; anchor relative paths at the run root
        a.out = str(HERE.parent / a.out)

    full_adata = None
    for fold in [int(f) for f in a.folds.split(",")]:
        od = Path(a.out) / a.model / a.dataset / f"fold_{fold}"
        if (od / "deg_mean_based.json").exists() or (od / "RUNNING").exists():
            print("SKIP done/running", od, flush=True)
            continue
        od.mkdir(parents=True, exist_ok=True)
        (od / "RUNNING").touch()
        cfg = yaml.safe_load(open(a.config_pattern.format(fold=fold)))
        ckpt = Path(a.ckpt_pattern.format(fold=fold)) if a.ckpt_pattern else Path(cfg["training"]["output_dir"]) / "ot_gene_pert_model.pth"
        if a.split_pattern:
            cfg["data"]["split_json_path"] = a.split_pattern.format(fold=fold)
        if a.h5ad:
            cfg["data"]["h5ad_path"] = a.h5ad
        cfg["training"]["output_dir"] = str(od)
        cfg["training"]["wandb_run_name"] = f"infer_{a.model}_{a.dataset}_{fold}"
        cfg_path = od / "config.yaml"
        yaml.safe_dump(cfg, open(cfg_path, "w"))
        R.patch(ckpt)
        R.run_main(cfg_path)
        (od / "ot_gene_pert_model.pth").unlink(missing_ok=True)  # copy of the source checkpoint

        cap = {c: v.mean(0).cpu().numpy() for c, v in R.CAPTURE.items()}
        np.savez_compressed(od / "pred_means.npz", conds=np.array(list(cap)), means=np.stack(list(cap.values())))
        n_vars = next(iter(cap.values())).shape[0]
        split_json = Path(cfg["data"]["split_json_path"])
        if full_adata is None:
            full_adata = ad.read_h5ad(cfg["data"]["h5ad_path"])
        eval_adata, feat = TX.align_feature_space(full_adata, n_vars, a.dataset)
        if eval_adata.n_vars != n_vars:
            raise ValueError(f"feature mismatch {eval_adata.n_vars} vs {n_vars}")
        obs = eval_adata.obs["condition"].astype(str).to_numpy()
        ctrl_mean = np.asarray(eval_adata.X[obs == "ctrl"].mean(0)).reshape(-1)
        truth = deg_mean.truth_sets(eval_adata)
        report = {"checkpoint": str(ckpt), "split": str(split_json), "h5ad": cfg["data"]["h5ad_path"],
                  "feature_space": feat, "n_control_cells": int((obs == "ctrl").sum()), "scope": a.scope}

        if a.scope == "txpert":
            fm, rows = R.txpert_score(a.dataset, fold, full_adata)
            json.dump(fm, open(od / "txpert_convention_metrics.json", "w"), indent=1)
            test_adata = TX.build_test_adata(eval_adata, split_json)
            cond2de = TX.build_condition_to_de_idx(test_adata)
            held = TX.condition_set_from_split(split_json)
            conds = sorted(c for c in cap if c in held and TX.valid_de_gene_indices(cond2de.get(c, []), test_adata.n_vars).size == 20)
        else:
            # main.py native set: held-out test conditions whose target gene is a measured feature
            sp = json.load(open(split_json))
            test = {deg_mean._strip(c) for c in sp["test_conds"]}
            measured = set(eval_adata.var_names.astype(str))
            if "gene_name" in eval_adata.var:
                measured |= set(eval_adata.var["gene_name"].astype(str))
            conds = sorted(c for c in cap if deg_mean._strip(c) in test and c.split("+")[0] in measured)
            report["n_test_conditions_split"] = len(test)
            report["n_captured_test_conditions"] = sum(deg_mean._strip(c) in test for c in cap)
        agg, per = deg_mean.score_conditions({c: cap[c] for c in conds}, ctrl_mean, truth, eval_adata.n_vars)
        report.update(agg)
        report["n_conditions"] = len(conds)
        report["per_condition"] = per
        if a.orig_metrics_pattern:
            orig = json.load(open(a.orig_metrics_pattern.format(fold=fold)))
            new = json.load(open(od / ("txpert_convention_metrics.json" if a.scope == "txpert" else "ot_gene_pert_metrics.json")))
            report["repro_check"] = {k: [new.get(k), orig.get(k)] for k in
                                     ("test/mse", "test/de_mse", "test/pseudo_bulked_pcc", "test/pseudo_bulked_delta_pcc_de", "test/wass2_dist")}
        json.dump(report, open(od / "deg_mean_based.json", "w"), indent=1)
        (od / "RUNNING").unlink(missing_ok=True)
        print("DEG", a.model, a.dataset, fold, {k: round(v, 4) for k, v in agg.items() if isinstance(v, float)},
              "n", len(conds), "repro", report.get("repro_check"), flush=True)


if __name__ == "__main__":
    main()
