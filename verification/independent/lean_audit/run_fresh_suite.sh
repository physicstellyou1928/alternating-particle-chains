#!/bin/bash
HERE="$(cd "$(dirname "$0")" && pwd)"
# Check Restate.lean against the FRESH (re-elaborated-from-source) oleans, write its olean,
# then run NegativeE.lean (which imports Restate) and Negative.lean against fresh oleans.
export PATH=$HOME/.elan/bin:$PATH
D=$HERE
OUT=$D/olean
cd "$HERE/../../../lean"
export LEAN_PATH="$OUT:$(lake env printenv LEAN_PATH)"
echo "=== Restate.lean (fresh oleans)"
lean -j 2 -R "$D" -o "$OUT/Restate.olean" -i "$OUT/Restate.ilean" "$D/Restate.lean"; echo "exit=$?"
echo "=== NegativeE.lean (fresh oleans)"
lean -j 2 "$D/NegativeE.lean" > "$D/NegativeE.out" 2>&1; echo "exit=$?"
grep -E "error" "$D/NegativeE.out" | sed "s#$D/##"
echo "=== Negative.lean (fresh oleans)"
lean -j 2 "$D/Negative.lean" > "$D/Negative_fresh.out" 2>&1; echo "exit=$?"
grep -E "error" "$D/Negative_fresh.out" | sed "s#$D/##"
