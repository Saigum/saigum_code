"""Held-out test evaluation of the new-split Norman scLAMBDA checkpoints.

Runs scLAMBDA's own evaluator (evaluate_sclambda_fixed_split_test_lowmem.py,
read-only from /scratch/saigum/source/scLAMBDA) with one change: on Norman the
DE gene sets for a ctrl+GENE condition come from the legacy GENE+ctrl key
whenever that key exists (comparison-table rule 5; the evaluator itself lets
the ctrl+GENE key win). This applies to both the top-20
rank_genes_groups_cov_all DE genes (DE MSE/PCC/dPCC/sign-flip) and the
top_non_dropout_de_20 DEG truth. Launch with the evaluator's own arguments;
pass --deg-control-cells 0 so DEG ranks against the mean of all control cells.
"""
import sys

SCLAMBDA_SCRIPTS = "/scratch/saigum/source/scLAMBDA/scripts"
DSCNOT = "/scratch/saigum/source/DistributedscNOT"
for p in (SCLAMBDA_SCRIPTS, DSCNOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_sclambda_fixed_split_test_lowmem as E  # noqa: E402
import benchmark_runs.evaluate_saved_txpert_checkpoints as TX  # noqa: E402


def _x_ctrl_wins(mapping):
    """Overwrite ctrl+GENE entries with the GENE+ctrl entry when one exists."""
    out = dict(mapping)
    for cond in list(mapping):
        parts = cond.split("+")
        if len(parts) == 2 and parts[1].lower() == "ctrl" and parts[0].lower() != "ctrl":
            out[f"ctrl+{parts[0]}"] = mapping[cond]
    return out


_orig_cond2de = TX.build_condition_to_de_idx
_orig_truth = E.true_de_sets
TX.build_condition_to_de_idx = lambda adata, *a, **k: _x_ctrl_wins(_orig_cond2de(adata, *a, **k))
E.true_de_sets = lambda adata: _x_ctrl_wins(_orig_truth(adata))

if __name__ == "__main__":
    raise SystemExit(E.main())
