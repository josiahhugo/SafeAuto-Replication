# Experiment 1: PDCE Component-Level Reproduction

## Objective
Investigate the original SafeAuto implementation of Position-Dependent Cross-Entropy (PDCE), focusing on numerical token recognition, Gaussian probability distributions, and position-dependent weighting. 

Investigating:
- If nearby digits receive higher probabilities
- If eariler digit positions influence later positions
- How changin sigma affects the proabilitiy distributions
- If different numerical formats are handled consistently
- If the implementation produces finite, valid loss values

## Experimental Setup

- Platform: Ubuntu 24.04.2 LTS via WSL2
- GPU: NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM
- Python: 3.10.22
- PyTorch: 2.0.1+cu118
- NumPy: 1.26.4
- SciPy: 1.11.4
- Source: `SafeAuto/llava/model/language_model/llava_llama.py`
- Experiment: `SafeAuto-Replication/pdce_audit.py`
- Results: `pdce_audit_results.csv`

## Methodology
Executed the original SafeAuto PDCE functions independently of the full multimodal foundation model. Tested two numerical values (12.46 and 8.100) across sigma values of 0.01, 0.15, 0.35, and 1.0. Measured weighted probability mass across digit positions and checked whether the resulting values remained finite. Also tested numerical recognition using standard and nonstandard number formats, with and without a terminating non-numerical token.

## Preliminary Findings
- The PDCE implementation uses Gaussian distributions centered on target digits
- Succuessive numerical positions receive cumulative weighting, giving earlier positions greater influence
- The original implementation applies different validation behavior to numerical sequences occuring at the end of an input
- Initial testing identified PDCE treatment of nonstandard terminal numerical sequences, including single-digit values and numbers with fewer decimal places than the expected format

## Results
**1. Sigma sensitivity**

For `12.46` at sigma = 0.35, weighted digit masses were:

- Position 1: 1.0000
- Position 2: 0.8469
- Position 3: 0.6074
- Position 4: 0.3124

At sigma = 1.0, the fourth position's mass decreased to approximately 0.001612.

Larger sigma values resulted in stronger attenuation of later digit positions.

**2. Numerical stability**

All eight tested number/sigma combinations returned finite values.

**3. Numerical-format inconsistency**

The implementation recognized four digits in both `12.46` and `12.46 `.

However, it recognized one digit in terminal `7` but zero digits in `7 `, and three digits in terminal `12.4` but zero digits in `12.4 `.

This demonstrates inconsistent numerical-format validation at sequence boundaries.

## Discussion

The results support the intended position-dependent weighting behavior of PDCE.

They also identify a boundary-condition inconsistency in the authors' numerical-token recognition logic. Terminal numerical sequences may receive PDCE treatment even when they do not match the expected formatting requirements.

This issue could potentially affect training when numerical tokens occur at sequence boundaries, although its impact on model predictions has not been established.

## Limitations

- Synthetic numerical inputs rather than BDD-X samples.
- No multimodal model training or fine-tuning.
- No comparison of actual vehicle control prediction RMSE.
- Only selected numerical formats and sigma values tested.
- No evaluation of how the boundary inconsistency affects prediction quality.

## Conclusion

Successfully executed and validated selected aspects of the original PDCE implementation. Confirmed finite outputs and position-dependent weighting across the tested settings, and identified a reproducible numerical-format handling inconsistency.

## Next Experiment

Reproduce SafeAuto's knowledge-enhanced safety verification component and evaluate how traffic-rule constraints affect predicted vehicle actions.


