import Counterexample

open AlternatingGaussian.PhysicalCell AlternatingChains.Fourier

-- Probe: elaborated types / definitions of the key repo objects
#check @AlternatingParticleChains.admissible_gaussian_counterexample
#check @AlternatingParticleChains.admissible_cells_and_energy_gap
#print AlternatingGaussian.PhysicalCell.coordinate
#print AlternatingGaussian.PhysicalCell.gaussianEnergy
#print AlternatingChains.Fourier.cellEnergy
#print AlternatingChains.Fourier.kernelWithoutSelf
#print AlternatingGaussian.PhysicalCell.ordered
#print AlternatingGaussian.PhysicalCell.sign
set_option pp.all true in
#print AlternatingGaussian.PhysicalCell.coordinate

example (J : ℤ) : (J % 4).toNat < 4 := by omega
example (J : ℤ) (j : ℕ) (h : (J % 4).toNat = j) : (j : ℤ) + 4 * (J / 4) = J := by omega

-- coordinate values
example : coordinate shifted 1 = 3/2 := by norm_num [coordinate, shifted]
example : coordinate shifted 3 = 5/2 := by norm_num [coordinate, shifted]
example : coordinate uniform 3 = 3 := by norm_num [coordinate, uniform]
