#!/bin/bash
HERE="$(cd "$(dirname "$0")" && pwd)"
# usage: run_lean.sh {repo|fresh} File.lean
#   repo : check against the repo's existing build products (= `lake env lean File.lean`)
#   fresh: check against the oleans re-elaborated from source by recompile_repo_sources.sh
export PATH=$HOME/.elan/bin:$PATH
cd "$HERE/../../../lean"
MODE=$1; F=$2
OUT=$HERE/olean
if [ "$MODE" = fresh ]; then
  export LEAN_PATH="$OUT:$(lake env printenv LEAN_PATH)"
  exec lean -j 2 "$F"
else
  exec lake env lean -j 2 "$F"
fi
