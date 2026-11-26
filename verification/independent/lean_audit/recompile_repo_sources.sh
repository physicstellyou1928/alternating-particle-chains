#!/bin/bash
HERE="$(cd "$(dirname "$0")" && pwd)"
# Re-elaborate (and kernel-check) every repo .lean source, in dependency order, writing
# fresh .olean files ONLY into the scratch directory (the repo is not touched; this is not
# `lake build`).  Later audit files are checked against these fresh oleans, so the
# guarantee is tied to the source text, not to possibly stale build products.
set -euo pipefail
export PATH=$HOME/.elan/bin:$PATH
SRC=$HERE/../../../lean
OUT=$HERE/olean
mkdir -p "$OUT"
cd "$SRC"
BASE_LP=$(lake env printenv LEAN_PATH)
export LEAN_PATH="$OUT:$BASE_LP"
for M in PhysicalCellCore ArithmeticBounds GaussianClass GaussianFourier PeriodFourGaussian \
         Direct ImageReindex ParticleEnergy PeriodicGaussian GaussianMargin \
         FourPointCounterexample Counterexample; do
  echo "=== compiling $M"
  rm -f "$OUT/$M.olean"
  if ! lean -j 2 -R "$SRC" -o "$OUT/$M.olean" -i "$OUT/$M.ilean" "$SRC/$M.lean" > "$OUT/$M.log" 2>&1; then
    cat "$OUT/$M.log"; echo "FAILED $M"; exit 1
  fi
  echo "  '#print axioms' lines: $(grep -c 'depends on axioms' "$OUT/$M.log" || true)"
  grep -iE "error|warning|sorry|sorryAx|ofReduceBool" "$OUT/$M.log" || echo "  (no error/warning/sorry text)"
  test -s "$OUT/$M.olean" || { echo "FAILED $M (no olean)"; exit 1; }
done
echo "=== all 12 repo modules re-elaborated into $OUT"
