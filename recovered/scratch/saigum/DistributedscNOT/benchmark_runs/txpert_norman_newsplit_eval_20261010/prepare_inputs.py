# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4/subagents/agent-a4aa9423e32b734bd.jsonl at 2026-10-10T11:39:58.600Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/txpert_norman_newsplit_eval_20261010/prepare_inputs.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:39:58.600Z; may differ from final version if later edited outside the transcripts. 
"""Build TxPert predict configs + split pickles for the Norman new split (inference only)."""
import json, pickle, yaml
from pathlib import Path
R = Path(__file__).resolve().parent
SRC_CFG = Path("/scratch/saigum_2/prior_run_artifacts/txpert/norman_true_single_gene_20260923/generated_configs/norman/gat")
for k in range(5):
    s = json.load(open(f"/scratch/saigum/DistributedscNOT/norman/fold_{k}.json"))
    d = R / "txpert_src/cache/fixed_splits/norman" / f"fold_{k}" / "splits"
    pickle.dump({"train": s["train_conds"], "val": s["val_conds"], "test": s["test_conds"]}, open(d / "train_test_split.pkl", "wb"))
    pickle.dump({"test_subgroup": {}}, open(d / "subgroup.pkl", "wb"))
    cfg = yaml.safe_load(open(SRC_CFG / f"fold_{k}.yaml"))
    assert cfg["datamodule"]["task_type"] == f"fixed_splits/norman/fold_{k}"
    cfg["mode"] = "predict"
    cfg["training"]["default_root_dir"] = str(R / "predictions/norman" / f"fold_{k}" / "trainer_root")
    cfg["training"]["checkpoint_dir"] = None
    yaml.safe_dump(cfg, open(R / "configs" / f"fold_{k}.yaml", "w"), sort_keys=False)
print("ok")
