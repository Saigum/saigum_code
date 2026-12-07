# RECOVERED from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl at 2026-10-10T11:11:53.332Z; original path /scratch/saigum/DistributedscNOT/benchmark_runs/missing_metrics_inference_20261010/scripts/deg_mean.py on gnode071; history replayed in order: heredoc-cat@2026-10-10T11:11:53.332Z; python-patch@2026-10-10T11:54:20.872Z; may differ from final version if later edited outside the transcripts. VERIFIED identical to /scratch/finish/4_otgenepert_deg_replogle/code/DistributedscNOT_original/benchmark_runs/missing_metrics_inference_20261010/scripts/deg_mean.py
"""Mean-based DEG recovery, the definition chosen for comparison_full.tex.

Truth = adata.uns['top_non_dropout_de_20'][condition key]; predicted = the
|truth| genes with largest |mean(predicted cells) - mean(control cells)|.
score_de / effect_rank_de are imported verbatim from
~/ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py (the evaluator
that produced the TxPert K562/RPE1 DEG values already in the table).
"""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "lowmem_eval", Path.home() / "ada_ws/scLAMBDA/scripts/evaluate_prediction_artifact_lowmem.py")
_lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lm)
score_de = _lm.score_de
effect_rank_de = _lm.effect_rank_de

DEG_KEYS = ("test/deg_overlap", "test/deg_accuracy", "test/deg_precision", "test/deg_recall",
            "test/deg_f1", "test/deg_jaccard", "test/deg_true_count", "test/deg_predicted_count")


def _strip(cond):
    parts = [p for p in str(cond).split("+") if p and p.lower() != "ctrl"]
    return "+".join(sorted(parts)) if parts else "ctrl"


def truth_sets(adata):
    """{normalised condition: set(gene idx)} from top_non_dropout_de_20 (keys like A549_X+ctrl_1+1)."""
    ident = {str(g): i for i, g in enumerate(adata.var_names)}
    for col in ("gene_name", "gene_symbols", "ensembl_id"):
        if col in adata.var:
            for i, g in enumerate(adata.var[col].astype(str)):
                ident.setdefault(g, i)
    out = {}
    items = list(adata.uns["top_non_dropout_de_20"].items())
    # Norman keeps both A549_X+ctrl and A549_ctrl+X keys for some single genes; both
    # normalise to the same condition. Make the X+ctrl key win (process it last), which
    # equals c0_target_aligned_norman_newsplit_20261004/data/relabel_mapping.json de_key
    # and main.py's DE lookup, independent of dict order.
    items.sort(key=lambda kv: str(kv[0]).split("_")[1].endswith("+ctrl") if str(kv[0]).count("_") >= 2 else False)
    for key, genes in items:
        parts = str(key).split("_")
        cond = parts[1] if len(parts) >= 3 else str(key)
        out[_strip(cond)] = {ident[str(g)] for g in np.asarray(genes).reshape(-1) if str(g) in ident}
    return out


def score_conditions(pred_means, ctrl_mean, truth, n_vars):
    """pred_means: {condition: 1-D predicted mean}. Returns aggregated metrics + per-condition rows."""
    rows = {}
    for c, pm in pred_means.items():
        t = truth.get(_strip(c), set())
        if not t:
            continue
        pred = effect_rank_de(np.asarray(pm)[None, :], np.asarray(ctrl_mean)[None, :], len(t))
        rows[c] = score_de(pred, t, n_vars)
    agg = {k: float(np.mean([r[k] for r in rows.values()])) for k in DEG_KEYS} if rows else {}
    agg["test/deg_scored_conditions"] = len(rows)
    agg["test/deg_method"] = "mean-based: top-|truth| |pred mean - ctrl mean| vs top_non_dropout_de_20"
    return agg, rows
