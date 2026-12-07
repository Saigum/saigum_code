"""Re-score saved C0 checkpoints under the TxPert-recomputation conventions.

main.py runs unchanged except for two patches:
  * train_ot_gene_pert_model -> load the fold's saved checkpoint (no training);
  * collect_ot_gene_pert_predictions -> also keep predictions for held-out
    conditions whose target gene is not a measured feature (main.py drops
    those at scoring time). main.py's own metrics are still computed on its
    native subset and written to the new output dir as a reproduction check.

The captured predictions for all embeddable held-out conditions are then
scored with benchmark_runs/evaluate_saved_txpert_checkpoints.py functions
(raw h5ad, all control cells, evaluator DE-20), exactly as TxPert was.
Nothing is written to the original C0 run directories.
"""
import argparse
import json
import os
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(os.environ.get("DSCNOT_REPO", "/scratch/saigum/DistributedscNOT"))  # gnode074: set DSCNOT_REPO
LAB = REPO / "benchmark_runs/fast_retrieval_lab_20260928"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "benchmark_runs"))
os.chdir(REPO)
os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"

import anndata as ad  # noqa: E402

import main as M  # noqa: E402
import evaluate_saved_txpert_checkpoints as TX  # noqa: E402

C0_ROOT = REPO / "benchmark_runs/signed_retrieval_v2/signed_retrieval_v2_all_folds"
C0_ALIAS = "retrieval_composed_delta_entmax_retrieval_pretrain_deweighted_v2"
CAPTURE: dict = {}


def patch(ckpt_path):
    orig_collect = M.collect_ot_gene_pert_predictions

    def fake_train(artifacts, model, **kw):
        state = torch.load(ckpt_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=True), None
        return model, defaultdict(list)

    def capture_collect(model, *, gene2num, **kw):
        aug = dict(gene2num)
        extra = {}
        loader = kw["test_loader"]
        for name in loader.pert_names:
            g = M.condition_to_primary_pert(str(name))
            if g not in aug:
                aug[g] = len(aug) + 10_000_000
                extra[aug[g]] = g
        out = orig_collect(model, gene2num=aug, **kw)
        preds, diag = (out if isinstance(out, tuple) else (out, None))
        inv = {v: k for k, v in aug.items()}
        CAPTURE.clear()
        for pn, cells in preds.items():
            CAPTURE[f"{inv[pn]}+ctrl"] = torch.stack(cells).float()
        native = defaultdict(list, {pn: v for pn, v in preds.items() if pn not in extra})
        return (native, diag) if diag is not None else native

    M.train_ot_gene_pert_model = fake_train
    M.CollectPValues = lambda *args, **kw: {}  # p-values not needed; skips a slow step
    M.collect_ot_gene_pert_predictions = capture_collect


def run_main(cfg_path):
    src = open(REPO / "main.py").read()
    block = textwrap.dedent(src.split('if __name__ == "__main__":', 1)[1])
    sys.argv = ["main.py", "--config_path", str(cfg_path)]
    exec(compile(block, "main_entry", "exec"), M.__dict__)


def txpert_score(ds, fold, full_adata):
    split = C0_ROOT / "generated_configs"  # unused, kept for provenance
    split_json = REPO / f"benchmark_runs/retrieval_otgenepert_task_benchmark/splits/{ds}/fold_{fold}.json"
    n_vars = next(iter(CAPTURE.values())).shape[1]
    eval_adata, feat = TX.align_feature_space(full_adata, n_vars, ds)
    test_adata = TX.build_test_adata(eval_adata, split_json)
    cond2de = TX.build_condition_to_de_idx(test_adata)
    held = TX.condition_set_from_split(split_json)
    conds = sorted(c for c in CAPTURE if c in held and TX.valid_de_gene_indices(cond2de.get(c, []), test_adata.n_vars).size == 20)
    preds = {i: list(CAPTURE[c].cpu()) for i, c in enumerate(conds)}
    idx2pert = dict(enumerate(conds))
    mse = TX.mean_aggregated_pseudobulk_mse_exact(preds, test_adata, cond2de, idx2pert)
    flip = TX.sign_flip_exact(preds, test_adata, cond2de, idx2pert)
    pcc = TX.pseudobulk_pearson_exact(preds, test_adata, idx2pert, cond2de)
    dpcc = TX.pseudobulk_delta_pearson_exact(preds, test_adata, idx2pert, cond2de)
    dist = TX.distribution_metrics_exact(preds, test_adata, idx2pert, seed=fold)
    fold_metrics = {
        "test/mse": mse["pertwide_mse"], "test/de_mse": mse["pertwide_demse"],
        "test/pseudo_bulked_pcc": pcc["pcc_mean_gears"], "test/pseudo_bulked_pcc_de": pcc["pcc_mean_gears_de"],
        "test/pseudo_bulked_delta_pcc": dpcc["pcc_delta_mean"], "test/pseudo_bulked_delta_pcc_de": dpcc["pcc_delta_mean_de"],
        "test/signflip_percentage": flip["pertwide_flip_all"], "test/singflip_percentage_de": flip["pertwide_flip_de"],
        "test/wass2_dist": dist["wass2_mean"], "test/emd_dist": dist["emd_mean"],
        "test/sinkhorn_dist": dist["sinkhorn_mean"], "test/sliced_wasserstein_dist": dist["sliced_wasserstein_mean"],
        "test/mmd": dist["mmd_mean"],
        "test/n_heldout_conditions": len(held), "test/n_scored_conditions": len(conds),
        "feature_space": feat,
    }
    # per-condition rows for paired comparison with txpert_percond/*.csv
    obs = test_adata.obs["condition"].astype(str).to_numpy()
    X = test_adata.X
    ctrl = np.asarray(X[obs == "ctrl"].mean(0)).reshape(-1)
    measured = set(test_adata.var_names.astype(str)) | set(test_adata.var.get("gene_name", test_adata.var_names).astype(str))
    rows = []
    for c in conds:
        pm = CAPTURE[c].mean(0).cpu().numpy()
        tm = np.asarray(X[obs == c].mean(0)).reshape(-1)
        de = TX.valid_de_gene_indices(cond2de[c], len(tm))
        td, pd_ = tm - ctrl, pm - ctrl
        rows.append({
            "fold": fold, "condition": c, "target_measured": c.split("+")[0] in measured,
            "mse": float(((pm - tm) ** 2).mean()), "de_mse": float(((pm[de] - tm[de]) ** 2).mean()),
            "dpcc": TX.safe_pearsonr(td, pd_), "dpcc_de": TX.safe_pearsonr(td[de], pd_[de]),
            "pcc_de": TX.safe_pearsonr(tm[de], pm[de]),
            "flip": float((np.sign(td) != np.sign(pd_)).mean()), "flip_de": float((np.sign(td[de]) != np.sign(pd_[de])).mean()),
        })
    return fold_metrics, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--alias", default=C0_ALIAS)
    p.add_argument("--config_pattern", default=None,
                   help="config path with {ds} and {fold}; default is the C0 generated config for --alias")
    a = p.parse_args()
    out_root = LAB / "c0_rescore" / a.alias / a.dataset
    full_adata = None
    for fold in [int(f) for f in a.folds.split(",")]:
        od = out_root / f"fold_{fold}"
        od.mkdir(parents=True, exist_ok=True)
        src_cfg = (Path(a.config_pattern.format(ds=a.dataset, fold=fold)) if a.config_pattern
                   else C0_ROOT / "generated_configs" / a.dataset / a.alias / f"fold_{fold}.yaml")
        cfg = yaml.safe_load(open(src_cfg))
        ckpt = Path(cfg["training"]["output_dir"]) / "ot_gene_pert_model.pth"
        cfg["training"]["output_dir"] = str(od)
        cfg["training"]["wandb_run_name"] = f"c0_rescore_{a.dataset}_{fold}"
        cfg_path = od / "config.yaml"
        yaml.safe_dump(cfg, open(cfg_path, "w"))
        patch(ckpt)
        run_main(cfg_path)
        (od / "ot_gene_pert_model.pth").unlink(missing_ok=True)  # duplicate of the original checkpoint
        if full_adata is None:
            full_adata = ad.read_h5ad(REPO / "datasets" / a.dataset / a.dataset / "perturb_processed_embeddings.h5ad")
        fm, rows = txpert_score(a.dataset, fold, full_adata)
        json.dump(fm, open(od / "txpert_convention_metrics.json", "w"), indent=1)
        with open(od / "txpert_convention_percond.json", "w") as fh:
            json.dump(rows, fh)
        native = json.load(open(od / "ot_gene_pert_metrics.json"))
        orig = json.load(open(Path(ckpt).parent / "ot_gene_pert_metrics.json"))
        chk = {k: (round(native[k], 4), round(orig[k], 4)) for k in ("test/mse", "test/de_mse", "test/pseudo_bulked_delta_pcc", "test/pseudo_bulked_delta_pcc_de")}
        print("NATIVE_REPRO (rerun, recorded)", a.dataset, fold, chk, flush=True)
        print("TXPERT_CONV", a.dataset, fold, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in fm.items() if k != "feature_space"}), flush=True)


if __name__ == "__main__":
    main()
