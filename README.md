# SafeAuto Replication — PDCE, Probabilistic Safety Verification, and Hard-Rule Filtering

**CSCE 4201 — Introduction to Artificial Intelligence**

An independent, **component-level reproduction and safety-analysis project** based on *SafeAuto: Knowledge-Enhanced Safe Autonomous Driving with Multimodal Foundation Models* (ICML 2025).

**Original research repository:** https://github.com/AI-secure/SafeAuto

## Overview

SafeAuto combines multimodal foundation models with position-dependent numerical training objectives, retrieved driving knowledge, and a probabilistic graphical model (PGM) for traffic-rule reasoning. This project examines two released components **without training or running the full multimodal model**, and implements an additional constrained-inference safety filter.

The goal is to understand which behaviors can be reproduced using the public implementation, identify implementation limitations, and test whether explicit enforcement of encoded rules changes safety-rule compliance.

## Motivation

Autonomous driving is a safety-critical cyber-physical application. I chose SafeAuto because it connects AI reasoning with the challenge of ensuring that learned decision-making systems respect explicit safety constraints. The work also aligns with my interests in AI, embedded systems, cybersecurity, and cyber-physical systems security.

## Summary of results

| Study | Evaluation | Main result |
|---|---|---|
| **Experiment 1 — PDCE audit** | Two synthetic numbers, four sigma values, and boundary-format tests | All 8 distribution cases produced finite outputs; later digit-position mass decreased as sigma increased; end-of-sequence numerical-format behavior differed from terminated numbers |
| **Experiment 2 — Original PGM** | 7 synthetic scenarios | The pretrained PGM retained all 6 originally rule-violating actions |
| **Experiment 2 — Original PGM** | 2,123 released BDD-X predicate vectors | 1,011/2,123 correct action labels (**47.62%**), 0/2,123 violations of the 10 designated encoded hard rules |
| **Experiment 3 — Proposed extension** | Same 7 synthetic scenarios | Hard-rule filter reduced encoded-rule violations from **6/7 (85.71%) to 0/7 (0%)** |
| **Experiment 3 — Proposed extension** | Same 2,123 BDD-X predicate vectors | **47.62% accuracy** both before and after filtering; 0 changed actions, 0 abstentions |

**Important:** The BDD-X evaluation vectors contain only **36 columns** and are missing the **16 MLLM action predicates**; those values are zero-padded by the original PGM code. These results are **not** a reproduction of the paper's end-to-end BDD-X speed/course RMSE or its published traffic-rule violation improvements. The synthetic rule-compliance result should **not** be interpreted as proof of real-world driving safety.

## Project structure

The original authors' repository is a **sibling folder**, not a modified dependency inside this project's source tree:

```text
safeauto_replication/
├── SafeAuto/                        # Original authors' source, checkpoints, data
└── SafeAuto-Replication/            # This replication project
    ├── README.md
    ├── experiment_1/
    │   ├── pdce_audit.py
    │   ├── pdce_audit_results.csv
    │   └── experiment1.md
    ├── experiment_2/
    │   ├── safety_verification.py
    │   ├── diagnose_pgm.py
    │   ├── compare_hard_rules.py
    │   ├── experiment2.md
    │   ├── experiment3.md
    │   └── results/
    │       ├── pgm_synthetic_scenarios.csv
    │       ├── pgm_bddx_evaluation.csv
    │       ├── pgm_summary.json
    │       ├── pgm_rule_weights.csv
    │       ├── pgm_action_diagnostics.csv
    │       ├── pgm_diagnostic_summary.json
    │       ├── constrained_synthetic.csv
    │       ├── constrained_bddx.csv
    │       └── constrained_summary.json
    ├── scripts/
    │   └── generate_figures.py
    ├── figures/
    │   ├── fig1_pdce_sigma.png
    │   ├── fig2_synthetic_violations.png
    │   ├── fig3_bddx_accuracy.png
    │   └── fig4_rule_weights.png
    └── report/
        └── results_tables.md
```

## Experimental findings

### Experiment 1: PDCE numerical behavior

The audit exercises selected **original** `get_kl_weight()` and `calculate_probabilities()` methods using synthetic numeric inputs (`12.46` and `08.100`) at sigma values 0.01, 0.15, 0.35, and 1.0. The outputs remained finite in all eight distribution cases. A format-boundary test found that terminal `7` and `12.4` were recognized differently from `7 ` and `12.4 `, suggesting inconsistent validation of numerical formats at sequence boundaries.

This is a **component implementation audit**, not a controlled comparison of PDCE training against ordinary cross-entropy or an evaluation of driving prediction accuracy.

![PDCE sensitivity](figures/fig1_pdce_sigma.png)

Full details: [Experiment 1 notes](experiment_1/experiment1.md).

### Experiment 2: Original PGM safety verification

Loaded the authors' pretrained BDD-X PGM weights and their publicly released evaluation vectors. The PGM scores 16 candidate high-level actions using 35 weighted logical formulas, including 10 rules designated as hard rules.

- **Synthetic scenarios:** six of seven proposed actions violated an encoded hard rule, and all six remained unchanged after original PGM inference.
- **Released BDD-X vectors:** action-label agreement was **47.62% (1,011 / 2,123)** and there were **zero** violations of the 10 designated hard rules among selected actions.
- **Diagnostic:** in the synthetic red-light acceleration case, the agreement-rule contribution (+10.0495) slightly outweighed the red-light-rule penalty (−10.0232) when comparing acceleration with a compliant alternative. Similar weight imbalances were observed in other synthetic cases.

The authors' `validate_instance()` detects hard-rule violations, but `infer_action_probability()` uses a **weighted softmax**, not strict hard-constraint elimination.

![Rule-weight comparison](figures/fig4_rule_weights.png)

Full details: [Experiment 2 notes](experiment_2/experiment2.md).

### Experiment 3: Hard-rule filtering — independent extension

I implemented a **separate modification**, leaving the authors' source and pretrained weights unchanged. For a given set of conditions, this extension scores the same candidate actions but rejects actions violating any of the original BDD-X configuration's 10 hard rules. If no candidates satisfy all ten rules, the filter **abstains**.

On the seven synthetic scenarios, encoded-rule violations decreased from **85.71% to 0%**, with six changed actions. On the 2,123 released BDD-X vectors, the filter changed **no** actions and preserved the original **47.62%** action-label agreement. No abstentions occurred on either test set.

![Synthetic rule-violation comparison](figures/fig2_synthetic_violations.png)

![BDD-X action accuracy](figures/fig3_bddx_accuracy.png)

A filtered action that satisfies the ten encoded rules is **not guaranteed to be safe or appropriate in real traffic**; for example, the synthetic probes often selected `Keep` as the highest-scoring compliant alternative.

Full details: [Experiment 3 notes](experiment_2/experiment3.md).

## Reproducing the experiments

**Environment used for reported runs:** Ubuntu 24.04.2 LTS on WSL2; NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM); Python 3.10.22; PyTorch 2.0.1+cu118; NumPy 1.26.4; SciPy 1.11.4. The component tests run on CPU arrays and do not require training the full model.

These instructions assume the upstream `SafeAuto/` repository, its BDD-X pretrained `pgm/ckpts/pgm/bddx_weights.npy`, and `pgm/predicates/bddx/eval_vectors.pkl` are already present **beside** `SafeAuto-Replication/`.

```bash
conda activate safeauto
cd ~/to_your/desired_folder/SafeAuto-Replication

python experiment_1/pdce_audit.py
python experiment_2/safety_verification.py
python experiment_2/diagnose_pgm.py
python experiment_2/compare_hard_rules.py
python scripts/generate_figures.py
```

**Note:** The PDCE script reads the authors' `llava_llama.py` through the source path configured in `experiment_1/pdce_audit.py`. Verify that it targets `../../SafeAuto/llava/model/language_model/llava_llama.py` when executed from the `experiment_1` script directory. The PGM scripts resolve the sibling repository automatically.

Install Matplotlib in the active environment if the figure script cannot import it:

```bash
python -m pip install matplotlib
```

The figure generation script reads existing local result files; it does not retrain the authors' model.

## Limitations and scope

- No full multimodal fine-tuning, image/video inference, or RAG-based evaluation was performed.
- The 36-column released BDD-X evaluation vectors omit the 16 MLLM action predicates, so the original implementation pads them with zeros.
- Rule violations are measured **only** against the 10 designated BDD-X hard rules; these are not an exhaustive or legally validated representation of traffic safety.
- Seven synthetic probes cannot estimate real-world safety improvement or generalization.
- PDCE was audited at a component level; improvements in numerical prediction loss or RMSE were **not** demonstrated.
- The constrained implementation is a **new experiment**, not a feature claimed for the published SafeAuto method.
- Reported batch runtimes measure combined scoring and filtering, not isolated filter overhead.

## Reference and attribution

Original paper: *SafeAuto: Knowledge-Enhanced Safe Autonomous Driving with Multimodal Foundation Models* (ICML 2025). Source and pretrained artifacts: [AI-secure/SafeAuto](https://github.com/AI-secure/SafeAuto).

The original source, dataset artifacts, and pretrained checkpoints belong to their respective authors. Experimental scripts, independent diagnostic analysis, and strict hard-rule filtering described in this repository are part of this CSCE 4201 reproduction project.




