import Restate

/-! Negative tests on MY OWN energy `LeanAudit.E` (compiled from Restate.lean).
NEG examples are false and must fail; POS / REFUTE examples must succeed. -/

open LeanAudit

-- POS-E1: the restated inequality and gap
example : E X < E U := T1_restated_realspace.2.2.2.2.1
example : (1/36 : ℝ) < E U - E X := T1_restated_realspace.2.2.2.2.2

-- NEG-E1: reversed inequality
example : E U < E X := by
  linarith [T1_restated_realspace.2.2.2.2.2, T1_restated_fourier.2]

-- NEG-E2: E(X) < E(U) - 1
example : E X < E U - 1 := by
  linarith [T1_restated_realspace.2.2.2.2.2, T1_restated_fourier.2]

-- NEG-E3: the two cells have equal energy
example : E X = E U := by
  linarith [T1_restated_realspace.2.2.2.2.2, T1_restated_fourier.2]

-- NEG-E4: brute-force automation on my definition
example : E U < E X := by
  norm_num [E, Ef, summand, s, pos, res, fpot, U, X]

-- REFUTE-E1: the reversed inequality is refutable
example : ¬ (E U < E X) := not_lt.2 T1_restated_fourier.2.le

-- POS-E3: summability of the infinite inner series, any cell
example (x : Fin 4 → ℝ) (i : Fin 4) : Summable (summand fpot x i) := summand_summable x i
