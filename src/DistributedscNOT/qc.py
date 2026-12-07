from pathlib import Path
import shutil

roots = {
  "baseline_retrieval_rerun": Path("benchmark_runs/fivefold_reruns/adamson_norman_dixit_rerun_20260630/runs"),
  "retrieval_composed_delta": Path("benchmark_runs/fivefold_reruns/retrieval_composed_delta_adamson_norman_dixit_5fold_v1/runs"),
  "retrieval_ablations": Path("benchmark_runs/fivefold_retrieval_prior_ablations/retrieval_prior_ablations_gnode075/runs"),
  "metric_pretrain": Path("benchmark_runs/fivefold_retrieval_prior_ablations/retrieval_only_metric_pretrain_three_datasets_v1/runs"),
  "metric_pretrain_long": Path("benchmark_runs/fivefold_retrieval_prior_ablations/retrieval_only_metric_pretrain_long_three_datasets_v1/runs"),
}

datasets = {"adamson", "dixit", "norman"}
out = Path("reproducibility")
out.mkdir(exist_ok=True)

copied = 0
for root in roots.values():
  for src in sorted(root.glob("*/*/fold_*/ot_gene_pert_model.pth")):
      dataset, model, fold = src.parts[-4], src.parts[-3], src.parts[-2]
      if dataset not in datasets:
          continue
      fold_num = fold.replace("fold_", "")
      dst = out / f"{dataset}_fold_{fold_num}_{model}.pth"
      if dst.exists():
          raise FileExistsError(f"Refusing to overwrite existing file: {dst}")
      shutil.copy2(src, dst)
      copied += 1
      print(f"{src} -> {dst}")

print(f"Copied {copied} checkpoints to {out}")