#!/usr/bin/env bash
# Rerun the whole verification suite through the resource meter.
#   bash verification/run_all.sh          quick suite (a few minutes)
# Every program's cores / CPU time / memory / wall time is appended to
# verification/results/ledger_run_all.jsonl; each program's stdout/stderr goes to verification/results/logs/.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
V="$ROOT/verification"; IND="$V/independent"; OUT="$V/results"; LOG="$OUT/logs"
mkdir -p "$LOG"
export PATH="$HOME/.elan/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
LEDGER="$OUT/ledger_run_all.jsonl"
pass=0; fail=0; FAILED=()

run() {   # run <label> <expect: ok|fail> <dir> <cmd...>
  local label="$1" expect="$2" dir="$3"; shift 3
  ( cd "$dir" && python3 "$V/tools/measure.py" --label "$label" --agent run_all --ledger "$LEDGER" -- "$@" ) \
      > "$LOG/${label//[^A-Za-z0-9_.-]/_}.log" 2>&1
  local rc=$?
  if { [ "$expect" = ok ] && [ $rc -eq 0 ]; } || { [ "$expect" = fail ] && [ $rc -ne 0 ]; }; then
    printf '  [PASS] %s\n' "$label"; pass=$((pass+1))
  else
    printf '  [FAIL] %s (exit %s, see %s)\n' "$label" "$rc" "$LOG/${label//[^A-Za-z0-9_.-]/_}.log"; fail=$((fail+1)); FAILED+=("$label")
  fi
}

echo "== 1. Lean 4 formal proofs =="
run lean_build                ok   "$ROOT/lean" lake build
run lean_main_theorems_axioms ok   "$ROOT/lean" lake env lean Counterexample.lean
run lean_independent_restate  ok   "$ROOT/lean" lake env lean "$IND/lean_audit/Restate.lean"
run lean_negative_tests_must_fail fail "$ROOT/lean" lake env lean "$IND/lean_audit/Negative.lean"

echo "== 2. The repository's own Python checks =="
for s in code/verify_chains.py code/verify_stability.py code/verify_dilute_crystallization.py \
         code/verify_gaussian_infimum.py notes/first-instability/verify_first_mode.py; do
  run "repo_$(basename "$s" .py)" ok "$ROOT" python3 "$s"
done

echo "== 3. Independent checks (written from scratch, Arb ball arithmetic / sympy / mpmath) =="
run T1_BKN_literal_energy_arb      ok "$IND/lit_bkn"           python3 certify_T1.py
run T1_direct_vs_fourier_arb       ok "$IND/rigorous_numerics" python3 part1_T1.py
run T1_fourier_proof_facts         ok "$IND/rigorous_numerics" python3 part2_fourier_facts.py
run T1_scale_family_threshold      ok "$IND/rigorous_numerics" python3 part3_scale_family.py
run T1_repeated_cells_and_eps      ok "$IND/rigorous_numerics" python3 part4_repeat_eps.py
run P2_true_range                  ok "$IND/rigorous_numerics" python3 part5_P2_range.py
run T1_proof_audit                 ok "$IND/audit_gauss"       python3 audit_thm1.py
run T1_lean_numeric_crosscheck     ok "$IND/lean_audit"        python3 numeric_crosscheck.py
run T3_symbolic_proof_steps        ok "$IND/audit_riesz"       python3 s1_symbolic.py
run T3_arb_certificates            ok "$IND/audit_riesz"       python3 s7_arb_certify.py
run T4_constants_certified         ok "$IND/audit_dilute"      python3 certify_constants.py
run thresholds_insertion_cert      ok "$IND/landscape"         python3 insertion_cert.py
run thresholds_context_checks      ok "$IND/landscape"         python3 context_checks.py
run hessian_fd_vs_fourier          ok "$IND/landscape"         python3 hessian_check.py
run stretched_exp_family           ok "$IND/critic"            python3 c3_stretched.py

echo
echo "passed: $pass   failed: $fail"
[ $fail -eq 0 ] || { printf '  failed: %s\n' "${FAILED[@]}"; exit 1; }
