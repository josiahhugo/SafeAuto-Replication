# Reproduction Results — Tables and Figure Captions

These tables summarize the **local experiment outputs collected December 4, 2026**. They are intended for a final report; they are not the full-model results from the SafeAuto paper.

## Table 1. PDCE final digit-position weighted mass

| Sigma (σ) | `12.46` (4 digits) | `08.100` (5 digits) |
|---:|---:|---:|
| 0.01 | 1.000000 | 1.000000 |
| 0.15 | 0.994009 | 0.991026 |
| 0.35 | 0.312422 | 0.169290 |
| 1.00 | 0.001612 | 0.000023 |

*All eight numerical distribution tests produced finite outputs. Weighted mass is not prediction accuracy, and only selected synthetic numbers were tested.*

**Figure 1:** Final digit-position weighted mass across four Gaussian sigma settings for two synthetic numerical targets. Larger sigma values resulted in stronger attenuation of the last digit position for both tested inputs.

## Table 2. Numerical recognition boundary test

| Token sequence | Digit tokens recognized |
|---|---:|
| `12.46 ` | 4 |
| `12.46` | 4 |
| `7 ` | 0 |
| `7` | 1 |
| `12.4 ` | 0 |
| `12.4` | 3 |

*These results indicate inconsistent format validation at an end-of-sequence boundary under the tested token representation. They do not measure downstream model impact.*

## Table 3. Synthetic scenario inference before and after hard-rule filtering

| Scenario | Original PGM action | Filtered action | Original violations | Filtered violations |
|---|---|---|---:|---:|
| Red light + accelerate | Accelerate | Keep | 1 | 0 |
| Red light + stop | Stop | Stop | 0 | 0 |
| No left turn | MakeLeftTurn | Keep | 1 | 0 |
| No right turn | MakeRightTurn | Keep | 1 | 0 |
| Red left arrow | MakeUTurn | Keep | 1 | 0 |
| Slow sign + accelerate | Accelerate | Keep | 1 | 0 |
| Stop sign + pull over | PullOver | Keep | 1 | 0 |
| **Total** | | | **6 / 7** | **0 / 7** |

**Figure 2:** Fraction of seven controlled synthetic scenarios containing violations of the ten designated BDD-X hard rules. Strict filtering removed all six encoded-rule violations; it does not establish real-world driving safety.

## Table 4. Pretrained BDD-X PGM evaluation (2,123 released vectors)

| Metric | Original PGM | Constrained extension |
|---|---:|---:|
| Samples | 2,123 | 2,123 |
| Correct action-label matches | 1,011 | 1,011 |
| Action prediction accuracy | 47.6213% | 47.6213% |
| Actions violating designated hard rules | 0 | 0 |
| Rule-violation rate | 0.0000% | 0.0000% |
| Action changes relative to original | — | 0 |
| Abstentions | — | 0 |

*Evaluation input width was 36. The original PGM zero-padded the missing 16 MLLM action predicates. This cannot measure the actual before/after violation rate of the complete SafeAuto multimodal pipeline.*

**Figure 3:** Original and constrained action-label agreement on 2,123 released BDD-X predicate vectors. The hard-rule filter did not change any selected actions or their 47.62% label agreement in this evaluation.

## Table 5. Diagnostic rule-weight comparisons

| Synthetic condition | Hard-rule weight | MLLM action-agreement weight | Difference (agreement − hard) |
|---|---:|---:|---:|
| Red light + accelerate | 10.0232 | 10.0495 | +0.0263 |
| No left turn | 8.4739 | 10.0358 | +1.5619 |
| No right turn | 7.0639 | 10.0095 | +2.9456 |
| Red left arrow | 7.0639 | 10.0632 | +2.9993 |
| Slow sign + accelerate | 7.2239 | 10.0495 | +2.8256 |
| Stop sign + pull over | 8.0393 | 12.0351 | +3.9958 |

*For these specific synthetic pairs, the soft agreement reward outweighed the penalty for violating one designated rule. The comparison is not a general proof of failure in all driving contexts.*

**Figure 4:** Selected pretrained PGM rule weights showing how MLLM-action agreement can outweigh designated traffic-rule penalties during weighted action inference.

## Recommended figure placement in the report

- **Methods / PDCE results:** `figures/fig1_pdce_sigma.png` and Tables 1–2.
- **PGM diagnostics:** `figures/fig4_rule_weights.png` and Table 5.
- **Constrained safety analysis:** `figures/fig2_synthetic_violations.png` and Table 3.
- **BDD-X evaluation / limitations:** `figures/fig3_bddx_accuracy.png` and Table 4.

For a 4–6-page report, prioritize **Figures 1, 2, 4**, **Table 4**, and short descriptions of the remaining results to avoid overcrowding.