# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa.jsonl
# tool_use id toolu_011yaXrwrfrqDUHKLqk6cwD4 at 2026-10-15T08:14:04.804Z (UTC); ran on gnode074 unless noted
# Purpose: Dry-run: compute PT-RAG/OTGenePert Replogle + Norman W2/EMD cells with cells.py and compare to table
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | cd /tmp/claude-3339/-scratch-finish/57fb4e23-b414-4d3a-bc01-a19ff04e58aa/scratchpad && /home2/saigum/envs/gts/bin/python - <<'EOF'
# |    [python body below]
# | EOF

from cells import *
lines=open("/home2/saigum/comparison_full.tex").read().split("\n")
def table_cells(start, end, col):
    t={}
    for l in lines[start:end]:
        for lab,_ in ROWS:
            if l.startswith(lab) or l.startswith(lab.replace(" $"," ")):
                t[lab]=[c.strip() for c in l.rstrip("\\ ").split("&")][col]
    return t
# test formatter: State column (index 6) on K562 (lines 62-83) and RPE1 (104-125), plus all other cells' style round-trip
bad=0
for ds,(a,b) in zip(DS,[(61,83),(103,125)]):
    want=table_cells(a,b,6); got=column(state_ref(ds), blank=("test/mmd",))
    for lab in want:
        ok = want[lab]==got[lab]; bad+= not ok
        if not ok: print("MISMATCH",ds[9:13],lab,"table:",want[lab],"mine:",got[lab])
print("state cells checked, mismatches:",bad)

# ---- recorded output (truncated) ----
# > state cells checked, mismatches: 0
# > Shell cwd was reset to /scratch/finish
