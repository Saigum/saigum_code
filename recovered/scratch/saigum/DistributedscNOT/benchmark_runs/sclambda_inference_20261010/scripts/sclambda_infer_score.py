#!/usr/bin/env python3
# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-ac84fd1b4ce655b2d.jsonl at 2026-10-10T11:36:48.450Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/sclambda_inference_20261010/scripts/sclambda_infer_score.py on gnode071; history replayed in order: Write@2026-10-10T11:36:48.450Z; python-patch@2026-10-10T11:38:40.545Z; may differ from final version if later edited outside the transcripts. 
"""Inference-only scLAMBDA scoring from saved fixed-split checkpoints.

No training. Loads ckpt.pth ("Net" state dict), predicts every held-out test
perturbation from ALL control cells (same as the original evaluators:
evaluate_sclambda_fixed_split_test[_lowmem].py, prediction_control_cells=0),
and scores per condition:

* common metrics (MSE, PCC, delta-PCC, sign-flip) with the exact formulas of
  ~/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py
  (safe_pearson / normalized_log imported from it) -> reproduction check;
* DE metrics (DE MSE, DE PCC, DE delta-PCC, DE sign-flip) on the top-20
  genes of adata.uns['rank_genes_groups_cov_all'] (build_condition_to_de_idx,
  n_genes=20, from benchmark_runs/evaluate_saved_txpert_checkpoints.py);
* mean-based DEG recovery: truth = adata.uns['top_non_dropout_de_20'],
  predicted = top-|truth| genes by |pred mean - ctrl mean| over all controls
  (effect_rank_de / score_de imported verbatim from the lowmem scorer).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HOME = Path.home()
SCLAMBDA_REPO = HOME / "ada_ws" / "scLAMBDA"
DIST_REPO = Path("/scratch/saigum/DistributedscNOT")
SCORER = SCLAMBDA_REPO / "scripts" / "evaluate_prediction_artifact_lowmem.py"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--run-root", type=Path, required=True,
                   help="extracted sclambda_fixed_splits_20260907 directory")
    p.add_argument("--canonical-split-root", type=Path,
                   default=DIST_REPO / "benchmark_runs/retrieval_otgenepert_task_benchmark/splits")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--row-chunk", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    for path in (SCLAMBDA_REPO, SCLAMBDA_REPO / "scripts", DIST_REPO):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("lowmem_scorer", SCORER)
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)

    import anndata as ad
    import torch
    from sclambda.networks import Net
    from run_sclambda_fixed_split import load_gene_embeddings
    from benchmark_runs.evaluate_saved_txpert_checkpoints import (
        build_condition_to_de_idx, parse_condition_from_condition_name, valid_de_gene_indices)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ds, fold = args.dataset, args.fold
    run_dir = args.run_root / "runs" / ds / f"fold_{fold}"
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    ckpt = run_dir / "model" / "ckpt.pth"
    # The recorded split path lives under the deleted /scratch/saigum/scLAMBDA;
    # use the extracted copy and verify it equals the canonical split.
    split_path = args.run_root / "splits" / ds / f"fold_{fold}.json"
    split = sc.load_split(split_path)
    canon = sc.load_split(args.canonical_split_root / ds / f"fold_{fold}.json")
    split_equal = all(set(split[k]) == set(canon[k]) for k in ("train", "val", "test"))
    if not split_equal:
        raise RuntimeError("extracted split differs from canonical split")
    assert meta["dataset"] == ds and int(meta["fold"]) == fold and not meta.get("retrieval", False)

    single_gene = ds in {"replogle_k562_essential", "replogle_rpe1_essential", "replogle_62"}

    def norm(c: str) -> str:  # identical to the lowmem scorer's normalize_condition
        parts = [x for x in str(c).split("+") if x and x.lower() != "ctrl"]
        if not parts:
            return "ctrl"
        return parts[0] if single_gene else "+".join(parts)

    adata = ad.read_h5ad(meta["data_path"], backed="r")
    raw = np.asarray(adata.obs["condition"].astype(str).to_numpy())
    conds = np.asarray([norm(v) for v in raw], dtype=object)
    test_conditions = sorted({norm(c) for c in split["test"]} - {"ctrl"})
    train_val = {norm(c) for c in split["train"] + split["val"]} - {"ctrl"}
    assert not (set(test_conditions) & train_val), "test overlaps train/val"
    present = set(conds)
    test_conditions = [c for c in test_conditions if c in present]

    n_vars = int(adata.n_vars)
    ctrl_idx = np.flatnonzero(conds == "ctrl").astype(np.int64)
    ctrl_mean, ctrl_sum = sc.mean_and_sum_rows(adata.X, ctrl_idx, args.row_chunk)
    ctrl_log = sc.normalized_log(ctrl_sum)
    ctrl_dense = np.concatenate([sc.dense_rows(adata.X, ctrl_idx[s:s + args.row_chunk])
                                 for s in range(0, len(ctrl_idx), args.row_chunk)], axis=0)
    ctrl_centered = ctrl_dense - ctrl_mean.reshape(1, -1)
    del ctrl_dense

    # DE index sets.
    cond2de_raw = build_condition_to_de_idx(adata, n_genes=20)
    cond2de = {norm(k): v for k, v in cond2de_raw.items()}
    ident = {str(g): i for i, g in enumerate(adata.var_names)}
    if "ensembl_id" in adata.var:
        for i, g in enumerate(adata.var["ensembl_id"].astype(str)):
            if g not in {"nan", "None"}:
                ident[g] = i  # same precedence as the lowmem scorer (update)
    truth_de = {}
    for key, genes in adata.uns["top_non_dropout_de_20"].items():
        c = norm(parse_condition_from_condition_name(str(key)))
        truth_de[c] = {ident[str(g)] for g in np.asarray(genes).reshape(-1) if str(g) in ident}

    emb = load_gene_embeddings(Path(meta["gene_embeddings"]))
    dim = next(iter(emb.values())).shape[0]
    missing = sorted({g for c in present for g in str(c).split("+") if g and g != "ctrl"} - set(emb))

    def pert_emb(c):
        genes = [g for g in c.split("+") if g and g.lower() != "ctrl"]
        if single_gene:
            genes = genes[:1]
        v = np.zeros(dim, dtype=np.float32)
        for g in genes:
            v += np.asarray(emb.get(g, np.zeros(dim, dtype=np.float32)), dtype=np.float32)
        return v

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net(x_dim=n_vars, p_dim=dim, latent_dim=int(meta["latent_dim"]),
              hidden_dim=int(meta["hidden_dim"]), retrieval_enabled=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    net.load_state_dict(state["Net"])  # strict
    net.eval()

    rows, de_rows = [], []
    pred_means = np.zeros((len(test_conditions), n_vars), dtype=np.float32)
    t0 = time.time()
    for ci, c in enumerate(test_conditions):
        pe = torch.as_tensor(pert_emb(c), device=device)
        psum = np.zeros(n_vars, dtype=np.float64)
        with torch.inference_mode():
            for s in range(0, ctrl_centered.shape[0], args.batch_size):
                xb = torch.from_numpy(ctrl_centered[s:s + args.batch_size]).to(device)
                out = net(xb, pe.unsqueeze(0).expand(xb.shape[0], -1))[0]
                out = out.float().cpu().numpy() + ctrl_mean.reshape(1, -1)
                psum += out.sum(axis=0, dtype=np.float64)
        n_pred = ctrl_centered.shape[0]
        pred_mean = (psum / n_pred).astype(np.float32)
        pred_sum = psum.astype(np.float32)
        pred_means[ci] = pred_mean
        gt_idx = np.flatnonzero(conds == c).astype(np.int64)
        gt_mean, gt_sum = sc.mean_and_sum_rows(adata.X, gt_idx, args.row_chunk)
        de_idx = valid_de_gene_indices(cond2de.get(c, []), n_vars)
        gt_log, pr_log = sc.normalized_log(gt_sum), sc.normalized_log(pred_sum)
        flips = np.sign(gt_mean - ctrl_mean) != np.sign(pred_mean - ctrl_mean)
        r = {
            "condition": c, "n_gt_cells": int(len(gt_idx)), "n_de_genes": int(len(de_idx)),
            "mse": float(np.mean((pred_mean - gt_mean) ** 2)),
            "de_mse": float(np.mean((pred_mean[de_idx] - gt_mean[de_idx]) ** 2)) if len(de_idx) else float("nan"),
            "pcc": sc.safe_pearson(gt_mean, pred_mean),
            "pcc_de": sc.safe_pearson(gt_mean[de_idx], pred_mean[de_idx]) if len(de_idx) else float("nan"),
            "delta_pcc": sc.safe_pearson(gt_log - ctrl_log, pr_log - ctrl_log),
            "delta_pcc_de": sc.safe_pearson((gt_log - ctrl_log)[de_idx], (pr_log - ctrl_log)[de_idx]) if len(de_idx) else float("nan"),
            "delta_pcc_mean": sc.safe_pearson(gt_mean - ctrl_mean, pred_mean - ctrl_mean),
            "delta_pcc_mean_de": sc.safe_pearson((gt_mean - ctrl_mean)[de_idx], (pred_mean - ctrl_mean)[de_idx]) if len(de_idx) else float("nan"),
            "signflip": float(np.mean(flips)),
            "signflip_de": float(np.mean(flips[de_idx])) if len(de_idx) else float("nan"),
        }
        truth = truth_de.get(c, set())
        if truth:
            pred_set = sc.effect_rank_de(pred_mean[None, :], ctrl_mean[None, :], len(truth))
            d = sc.score_de(pred_set, truth, n_vars)
            d["condition"] = c
            de_rows.append(d)
            r.update({k.removeprefix("test/"): v for k, v in d.items() if k != "condition"})
        rows.append(r)
        if ci % 50 == 0 or ci == len(test_conditions) - 1:
            print(f"[{ds} f{fold}] {ci + 1}/{len(test_conditions)} {c} t={time.time() - t0:.0f}s", flush=True)

    def mean_of(key, src):
        vals = [x[key] for x in src if key in x and np.isfinite(x[key])]
        return (float(np.mean(vals)) if vals else float("nan")), len(vals)

    metrics = {
        "dataset": ds, "model": "sclambda", "fold": fold,
        "scope": "held-out test conditions, fixed split (canonical retrieval_otgenepert_task_benchmark split)",
        "checkpoint_path": str(ckpt), "data_path": meta["data_path"], "split_path": str(split_path),
        "split_equals_canonical": split_equal,
        "n_test_conditions_in_split": len({norm(c) for c in split["test"]} - {"ctrl"}),
        "n_test_conditions_scored": len(rows), "n_control_cells_used_for_prediction": int(ctrl_centered.shape[0]),
        "missing_embedding_count": len(missing), "torch_seed": args.seed,
        "de_set": "top-20 of uns['rank_genes_groups_cov_all'] (build_condition_to_de_idx n_genes=20)",
        "deg_method": "mean-based: top-|truth| |pred mean - ctrl mean| (all controls) vs uns['top_non_dropout_de_20']",
    }
    for key in ("mse", "de_mse", "pcc", "pcc_de", "delta_pcc", "delta_pcc_de", "delta_pcc_mean", "delta_pcc_mean_de", "signflip", "signflip_de"):
        metrics[f"test/{key}"], metrics[f"test/{key}_n"] = mean_of(key, rows)
    for key in ("deg_overlap", "deg_accuracy", "deg_precision", "deg_recall", "deg_f1", "deg_jaccard",
                "deg_true_count", "deg_predicted_count"):
        metrics[f"test/{key}"], _ = mean_of(f"test/{key}", de_rows)
    metrics["test/deg_scored_conditions"] = len(de_rows)

    out = args.out_root / ds / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    import csv
    with (out / "per_condition.csv").open("w", newline="") as h:
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "condition", k))
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "pred_means.npz", conditions=np.asarray(test_conditions),
                        pred_mean=pred_means, ctrl_mean=ctrl_mean, var_names=np.asarray(adata.var_names))
    print(json.dumps(metrics, indent=2), flush=True)
    adata.file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
