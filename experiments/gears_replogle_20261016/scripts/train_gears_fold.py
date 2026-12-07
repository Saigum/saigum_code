"""Run the GEARS runner's worker mode with GEARS' per-perturbation test analyses disabled.

Unchanged: data loading, split filtering, model, hyperparameters, training,
best-validation model selection, save_model, and the runner's overall test
metrics (compute_metrics). Disabled (no-ops): deeper_analysis,
non_dropout_analysis and distribution_distance_analysis, both inside
GEARS.train and in the runner. On Replogle they took ~9.5 h per call
(K562 fold 0, 2026-10-17) and the table does not use them: every table
metric comes from score_gears_fold.py. Arguments are the runner's own.
"""
import sys

sys.path.insert(0, "/scratch/saigum/source/DistributedscNOT/benchmark_runs")
import gears.gears as GG  # noqa: E402
import run_gears_fixed_split_benchmark as G  # noqa: E402


def _skipped(*args, **kwargs):
    return {}


for mod in (GG, G):
    for name in ("deeper_analysis", "non_dropout_analysis", "distribution_distance_analysis"):
        if hasattr(mod, name):
            setattr(mod, name, _skipped)

if __name__ == "__main__":
    G.main()
