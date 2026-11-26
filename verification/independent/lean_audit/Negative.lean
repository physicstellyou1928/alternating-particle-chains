import Counterexample

/-!
Negative tests.  Every `example` tagged NEG states something FALSE (reversed inequality,
too-large gap, wrong CM sign, or `False`) and tries to prove it with the same tactics /
lemmas the repository uses.  Each one MUST produce an error.  The POS examples are
positive controls (true statements proved with the same tactics) and MUST succeed.
-/

open AlternatingGaussian.PhysicalCell AlternatingChain AlternatingGaussian.Direct
-- selective open (avoids the clash AlternatingChain.weight vs AlternatingChains.Fourier.weight)
open AlternatingChains.Fourier (cellEnergy signedCell kernelWithoutSelf particleEnergy cellPairs
  signedSites four_site_gaussian_counterexample)

-- POS-1: the Fourier statement itself, via linarith
example : cellEnergy (3/2) (5/2) < cellEnergy 1 3 := by
  linarith [AlternatingParticleChains.admissible_gaussian_counterexample.2]

-- POS-2: the real-space gap, re-proved with the repo's own script
example : (1/36 : ℝ) < gaussianEnergy uniform - gaussianEnergy shifted := by
  have h0 : 0 ≤ weight := weight_pos.le
  have h1 : weight < 1 := by linarith [weight_bounds.2]
  rw [gaussianEnergy_eq uniform uniform_admissible.1,
      gaussianEnergy_eq shifted shifted_admissible.1,
      periodEnergy_eq_energy uniform weight h0 h1,
      periodEnergy_eq_energy shifted weight h0 h1]
  linarith only [energy_difference weight h0 h1, shell_margin]

-- NEG-1: reversed Fourier inequality via linarith
example : cellEnergy 1 3 < cellEnergy (3/2) (5/2) := by
  linarith [AlternatingParticleChains.admissible_gaussian_counterexample.2]

-- NEG-2: reversed Fourier inequality via the repo's own `convert ... norm_num` step
example : cellEnergy 1 3 < cellEnergy (3/2) (5/2) := by
  convert four_site_gaussian_counterexample using 1 <;>
    norm_num [particleEnergy, cellPairs, signedSites, cellEnergy, signedCell]

-- NEG-3: E(X) < E(U) - 1 (false: the true gap is 0.0749)
example : gaussianEnergy shifted < gaussianEnergy uniform - 1 := by
  linarith [AlternatingParticleChains.admissible_cells_and_energy_gap.2.2]

-- NEG-4: reversed real-space inequality via the repo's own script
example : gaussianEnergy uniform < gaussianEnergy shifted := by
  have h0 : 0 ≤ weight := weight_pos.le
  have h1 : weight < 1 := by linarith [weight_bounds.2]
  rw [gaussianEnergy_eq uniform uniform_admissible.1,
      gaussianEnergy_eq shifted shifted_admissible.1,
      periodEnergy_eq_energy uniform weight h0 h1,
      periodEnergy_eq_energy shifted weight h0 h1]
  linarith only [energy_difference weight h0 h1, shell_margin]

-- NEG-5: a too-large gap 1/10 (false: true gap 0.07488) via the repo's own script
example : (1/10 : ℝ) < gaussianEnergy uniform - gaussianEnergy shifted := by
  have h0 : 0 ≤ weight := weight_pos.le
  have h1 : weight < 1 := by linarith [weight_bounds.2]
  rw [gaussianEnergy_eq uniform uniform_admissible.1,
      gaussianEnergy_eq shifted shifted_admissible.1,
      periodEnergy_eq_energy uniform weight h0 h1,
      periodEnergy_eq_energy shifted weight h0 h1]
  linarith [energy_difference weight h0 h1, shell_margin]

-- NEG-6: derive False from both top-level theorems
example : False := by
  linarith [AlternatingParticleChains.admissible_gaussian_counterexample.2,
    AlternatingParticleChains.admissible_cells_and_energy_gap.2.2]

-- NEG-7: reversed inequality by brute-force automation on the definitions
example : cellEnergy 1 3 < cellEnergy (3/2) (5/2) := by
  norm_num [cellEnergy, signedCell, kernelWithoutSelf]

-- NEG-8: wrong sign in the complete-monotonicity condition, repo's proof pattern
example : ∃ F : ℝ → ℝ, (∀ r : ℝ, Real.exp (-(r ^ 2) / 4) = F (r ^ 2)) ∧
    ∀ (n : ℕ) (s : ℝ), 0 ≤ s → 0 < (-1 : ℝ) ^ (n + 1) * iteratedDeriv n F s := by
  refine ⟨AlternatingParticleChains.squaredDistanceProfile, ?_, fun n s _ => ?_⟩
  · intro r
    unfold AlternatingParticleChains.squaredDistanceProfile
    congr 1
    ring
  · change 0 < (-1 : ℝ) ^ (n + 1) *
      (iteratedDeriv n (fun x : ℝ => Real.exp ((-1 / 4 : ℝ) * x))) s
    rw [iteratedDeriv_exp_const_mul]
    rw [← mul_assoc, ← mul_pow]
    exact mul_pos (pow_pos (by norm_num) _) (Real.exp_pos _)

-- NEG-9: the uniform cell is NOT strictly beaten by itself
example : cellEnergy 1 3 < cellEnergy 1 3 := by
  linarith [AlternatingParticleChains.admissible_gaussian_counterexample.2]

/-! REFUTE-n: the negations of the false statements, PROVED (must succeed).  This shows the
NEG statements are genuinely false in Lean's model, not merely unprovable by these tactics. -/

-- REFUTE-1/9: reversed Fourier inequality and strict self-comparison are refutable
example : ¬ (cellEnergy 1 3 < cellEnergy (3/2) (5/2)) :=
  not_lt.2 AlternatingParticleChains.admissible_gaussian_counterexample.2.le
example : ¬ (cellEnergy 1 3 < cellEnergy 1 3) := lt_irrefl _

-- REFUTE-4: reversed real-space inequality is refutable
example : ¬ (gaussianEnergy uniform < gaussianEnergy shifted) := by
  have := AlternatingParticleChains.admissible_cells_and_energy_gap.2.2
  intro h; linarith

-- REFUTE-8: the wrong-sign CM statement is refutable (n = 0, s = 0 gives -F 0 > 0, F 0 = 1)
example : ¬ ∃ F : ℝ → ℝ, (∀ r : ℝ, Real.exp (-(r ^ 2) / 4) = F (r ^ 2)) ∧
    ∀ (n : ℕ) (s : ℝ), 0 ≤ s → 0 < (-1 : ℝ) ^ (n + 1) * iteratedDeriv n F s := by
  rintro ⟨F, hF, hcm⟩
  have h1 := hcm 0 0 le_rfl
  have h2 := hF 0
  simp only [iteratedDeriv_zero, zero_add, pow_one] at h1
  norm_num at h2
  rw [← h2] at h1
  norm_num at h1
