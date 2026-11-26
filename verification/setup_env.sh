#!/usr/bin/env bash
# One-time setup of the verification environment (Linux, bash).
#  * Lean 4 toolchain manager elan (the toolchain version is pinned by lean/lean-toolchain)
#  * Python libraries for the independent checks
#  * Prebuilt mathlib .olean cache for the Lean project
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! command -v elan >/dev/null 2>&1 && [ ! -x "$HOME/.elan/bin/elan" ]; then
  curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o /tmp/elan-init.sh
  sh /tmp/elan-init.sh -y --default-toolchain none
fi
export PATH="$HOME/.elan/bin:$PATH"

python3 -m pip install --quiet mpmath sympy numpy scipy python-flint psutil

cd "$ROOT/lean"
lake exe cache get        # downloads prebuilt mathlib (~7 GB on disk)
echo "Setup complete. Now run: bash verification/run_all.sh"
