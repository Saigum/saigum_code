# RECOVERED inline code from transcript /home2/saigum/.claude/projects/-scratch-saigum-DistributedscNOT/03a0c672-5b10-4e09-9985-8d32a9784ae4.jsonl
# tool_use id toolu_015GaPcQNGoNJGPdgA2WFKK6 at 2026-10-10T13:38:52.077Z (UTC); ran on gnode071
# Purpose: Brace/column-count check of tex after 2026-10-10 gap fill
# Full original Bash command (shell context) is reproduced below as comments; the python heredoc body follows.
#
# | python3 - <<'EOF'
# |    [python body below]
# | EOF

import re
from pathlib import Path
s=Path.home().joinpath('comparison_full.tex').read_text()
print('braces', s.count('{')-s.count('}'), 'dollars even', s.count('$')%2==0)
ncol=None
for l in s.split('\n'):
    m=re.match(r'\\begin\{tabular\}\{(l r*)\}', l.replace(' ',''))
    if l.startswith('\\begin{tabular}'): ncol=len(re.search(r'\{(l?r+)\}',l).group(1)); continue
    if ' & ' in l and ncol:
        n=len(l.rstrip()[:-2].split(' & '))
        if n!=ncol: print('BAD',n,ncol,l[:80])
print('ok')

# ---- recorded output (truncated) ----
# > braces 0 dollars even True
# > ok
