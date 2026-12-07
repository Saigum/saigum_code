#!/bin/bash
# usage: make_runlog.sh <dest run.log> <log>...  concatenates step logs, dropping numba/TBB warnings, tqdm redraws and
# site-packages TRACE lines (kept: TRACE lines resolving outside site-packages), and caps at 2 MB.
dest=$1; shift
for f in "$@"; do echo "########## $f"; grep -v -E "NumbaWarning|warnings.warn\(|site-packages/.*Warning|^TRACE .*site-packages" "$f" | sed 's/\r/\n/g' | grep -v -E "it/s\]$|s/it\]$" ; done | head -c 1900000 > "$dest"
ls -la "$dest"
