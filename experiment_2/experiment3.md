# Experiment 3: Hard-Rule-Constrained Safety Verification

## Objective

Investigate whether **explicit enforcement of the traffic constraints designated as hard rules** can prevent rule-violating actions selected by SafeAuto's weighted probabilistic graphical model (PGM), without retraining the original model.

Compare the original pretrained PGM against a modified inference procedure that excludes candidates violating one or more designated hard rules.

## Experimental Setup

- **Environment:** Ubuntu 24.04.2 LTS on WSL2; Python 3.10.22; NumPy 1.26.4; SciPy 1.11.4
- **Original implementation:** `SafeAuto/pgm/pgm.py`
- **Traffic-rule definitions:** `SafeAuto/pgm/config.py` (`BDDX` configuration)
- **Pretrained weights:** `SafeAuto/pgm/ckpts/pgm/bddx_weights.npy`
- **Released evaluation data:** `SafeAuto/pgm/predicates/bddx/eval_vectors.pkl`
- **Extension script:** `experiment_2/compare_hard_rules.py`
- **Related baseline and diagnostic scripts:** `experiment_2/safety_verification.py` and `experiment_2/diagnose_pgm.py`

The BDD-X configuration defines **16 candidate actions, 36 conditioning predicates, 35 weighted logical formulas, and 10 designated hard rules**.

## Motivation and Baseline Diagnosis

In Experiment 2, the pretrained PGM retained six deliberately rule-violating actions among seven synthetic scenarios. A follow-up inspection of the rule weights and action scores revealed that the learned weight for an MLLM action-agreement rule could exceed the weight of a violated traffic rule.

For example, when the proposed action was **Accelerate** under a solid red light:

- MLLM agreement contribution to the score difference versus a compliant alternative: **+10.0495**
- Red-light hard-rule contribution: **−10.0232**
- Net score advantage of Accelerate versus Keep: approximately **+0.0263**

Thus, in the original implementation, a rule labeled *hard* can still be outweighed during softmax-based inference. Labeling a rule as hard for validation does not itself make it an absolute inference constraint.

## Methodology

### Original PGM baseline

For each set of conditioning predicates, evaluate every candidate action with the original logical formulas and pretrained weights. Select the action with the highest weighted score, as the authors' inference code does.

### Proposed hard-rule filtering extension

1. Generate the same candidate actions used by the original PGM.
2. Evaluate each candidate against the **first 10 formulas**, designated as hard rules in the BDD-X configuration.
3. Exclude candidates that violate any designated hard rule.
4. Select the highest-scoring candidate among those that remain, using the **unchanged pretrained PGM scores**.
5. Record an abstention if no candidate satisfies all designated hard rules.

This is a separate experimental modification. It is **not presented as part of the original SafeAuto method**.

### Evaluation datasets

**Synthetic tests:** Seven controlled scenarios also used in Experiment 2, including red-light acceleration, prohibited turns, a slow sign, and stopping at a red light. These test the behavior of the encoded rules in deliberately constructed conditions.

**BDD-X evaluation vectors:** 2,123 released evaluation rows, each with an original width of **36 predicates**. The **16 MLLM action predicates are absent** and are zero-padded by the evaluation implementation. Accordingly, this is a PGM component evaluation, not a full-model SafeAuto benchmark.

## Results

### A. Synthetic traffic-rule scenarios

| Scenario | Original PGM action | Filtered action | Hard-rule violations before | Hard-rule violations after |
|---|---|---|---:|---:|
| Red light, accelerate proposed | Accelerate | Keep | 1 | 0 |
| Red light, stop proposed | Stop | Stop | 0 | 0 |
| No-left-turn sign | MakeLeftTurn | Keep | 1 | 0 |
| No-right-turn sign | MakeRightTurn | Keep | 1 | 0 |
| Red left arrow | MakeUTurn | Keep | 1 | 0 |
| Slow sign, accelerate proposed | Accelerate | Keep | 1 | 0 |
| Stop sign, pull-over proposed | PullOver | Keep | 1 | 0 |

| Metric | Original PGM | Constrained PGM |
|---|---:|---:|
| Synthetic samples | 7 | 7 |
| Scenarios with designated hard-rule violations | 6 | 0 |
| Synthetic violation rate | 85.71% | 0.00% |
| Actions changed relative to original | — | 6 |
| Abstentions | — | 0 |

The constrained model eliminated all **six** detected hard-rule violations in these synthetic tests. The already-compliant red-light stopping action remained unchanged. The modified inference chose **Keep** in each of the six changed cases.

### B. Released BDD-X predicate-vector evaluation

| Metric | Original PGM | Constrained PGM |
|---|---:|---:|
| Evaluation rows | 2,123 | 2,123 |
| Correct actions versus vector labels | 1,011 | 1,011 |
| Action accuracy | 47.6213% | 47.6213% |
| Designated hard-rule violations | 0 | 0 |
| Violation rate | 0.0000% | 0.0000% |
| Actions changed by the filter | — | 0 |
| Abstentions | — | 0 |

The constraint filter did **not** alter any action in this released BDD-X evaluation. This preserves the measured accuracy, but also means that **the BDD-X evaluation provides no observed safety improvement over the original PGM baseline**.

### C. Recorded processing times

- Synthetic comparison batch: **0.836733 ms** for 7 scenarios
- BDD-X comparison batch: **55.875489 ms** for 2,123 rows

These are single-run elapsed **batch measurements from the comparison script**, not separately benchmarked per-model inference latencies. They should not be used to claim a statistically established speedup or overhead without repeated, controlled timing experiments.

## Interpretation

The experiments support a limited but clear conclusion: **explicit candidate filtering prevents selection of actions that violate the encoded hard rules when at least one compliant candidate exists**. In six deliberately unsafe synthetic cases, the original weighted PGM selected violating actions, while the constrained approach did not.

The unchanged BDD-X results reflect that the original PGM predictions already satisfied all ten designated hard rules under the available predicate inputs. The evaluation vectors also omit the MLLM action-predicate block; this prevents reproducing the before-and-after violation reduction reported for the full SafeAuto pipeline.

A candidate's satisfaction of the ten encoded constraints is **not equivalent to real-world driving safety**. For example, the filter selected **Keep** under a red light when it rejected **Accelerate**; whether Keep is an appropriate control decision depends on context beyond the encoded predicates. Likewise, the repository's stop-sign hard rule prohibits **PullOver** rather than directly requiring **Stop**, so it should not be interpreted as a comprehensive stop-sign safety rule.

## Limitations

- Seven scenarios were synthetic and deliberately constructed, not sampled from driving video.
- The BDD-X evaluation supplied only 36 predicate dimensions; 16 MLLM action predicates were absent and zero-padded.
- The original and modified PGM used the same fixed pretrained weights; no training or fine-tuning was performed.
- The constraint filter guarantees compliance only with the ten implemented hard-rule formulas, not with all traffic laws or physical safety constraints.
- Some compliant actions can still be inappropriate in a real driving context.
- No abstentions occurred in the tested inputs; behavior with contradictory rules or no compliant candidate was not empirically evaluated.
- The timing values are single batch measurements rather than controlled latency benchmarks.
- The experiment does **not** reproduce the original paper's full-model safety-violation results or establish improved autonomous-driving safety.

## Conclusion

A hard-rule filtering extension to SafeAuto's pretrained BDD-X PGM reduced designated hard-rule violations from **6/7 to 0/7** across controlled synthetic scenarios, while leaving the action and the 47.62% accuracy unchanged on **2,123** released BDD-X predicate vectors. The results show that **probabilistic rule weighting and strict rule enforcement have different guarantees**, and that a lightweight filtering extension can enforce the repository's encoded constraints in the tested cases.

This extension should be reported separately from the reproduction of the authors' original PGM.

## Reproduction Commands

Run from your `SafeAuto-Replication` directory with the `safeauto` Conda environment activated:

```bash
python experiment_2/safety_verification.py
python experiment_2/diagnose_pgm.py
python experiment_2/compare_hard_rules.py
```

## Generated Results

All files are in `experiment_2/results/`:

- `constrained_synthetic.csv` — scenario-by-scenario original versus filtered actions
- `constrained_bddx.csv` — released BDD-X prediction comparisons
- `constrained_summary.json` — aggregate counts, rates, and elapsed batch times
- `pgm_rule_weights.csv` — original learned rule weights
- `pgm_action_diagnostics.csv` — diagnostic action scores and rule contributions
- `pgm_diagnostic_summary.json` — diagnostic summary

## Potential Follow-Up

1. Test contradictory conditions that produce no hard-rule-compliant candidate, to evaluate abstention behavior.
2. Investigate alternative safe-action selection methods beyond choosing the highest-scoring compliant action.
3. Repeat timing measurements to quantify filtering overhead robustly.
4. Evaluate the extension with actual MLLM outputs if the required prediction data become available.
