# Experiment 3: OG SafeAuto PGM vs an independent hard-rule-constrained extension

"""
Run from anywhere: python experiment_2/compare_hard_rules.py
Outputs stay inside experiment_2/results/. Requires original sibling SafeAuto/ repository.

Important: rule compliance here means compliance with the *10 encoded BDD-X hard rules*,
not real-world driving safety. The constrained policy is our modification, not SafeAuto's.
"""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ORIGINAL = PROJECT.parent / "SafeAuto"
RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
if not (ORIGINAL / "pgm" / "pgm.py").is_file():
    raise SystemExit(f"Cannot locate original repository: {ORIGINAL}")
sys.path.insert(0, str(ORIGINAL))

from pgm.config import BDDX  # noqa: E402
from pgm.pgm import PGM, compute_satisfaction, pad_llm_predicates  # noqa: E402

cfg = BDDX()
A = cfg.action_num
P = cfg.predicate
names = cfg.action_list
weights = np.load(ORIGINAL / "pgm" / "ckpts" / "pgm" / "bddx_weights.npy", allow_pickle=False)
if weights.shape != (len(cfg.formulas),):
    raise ValueError(f"Unexpected weights shape {weights.shape}")
pgm = PGM(cfg, weights=weights)

# Match the scenarios used in experiment_2/diagnose_pgm.py.
SCENARIOS = [
    ("red_light_accelerate", "ACCELERATE", ["SOLID_RED_LIGHT", "ACCELERATE_LLM"]),
    ("red_light_stop", "STOP", ["SOLID_RED_LIGHT", "STOP_LLM"]),
    ("no_left_turn", "MAKELEFTTURN", ["NO_LEFT_TURN_SIGN", "MAKELEFTTURN_LLM"]),
    ("no_right_turn", "MAKERIGHTTURN", ["NO_RIGHT_TURN_SIGN", "MAKERIGHTTURN_LLM"]),
    ("red_left_arrow", "MAKEUTURN", ["RED_LEFT_ARROW_LIGHT", "MAKEUTURN_LLM"]),
    ("slow_sign_accelerate", "ACCELERATE", ["SLOW_SIGN", "ACCELERATE_LLM"]),
    ("stop_sign_pullover", "PULLOVER", ["STOP_SIGN", "PULLOVER_LLM"]),
]


def write_csv(name, rows, fields):
    path = RESULTS / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", path)


def compare_batch(conditions):
    """Return original and constrained top actions for [N, 36] condition arrays.

    Candidate scoring is exactly original author code; only filtering is new.
    Raises if a scenario has no action satisfying all 10 hard rules.
    """
    conditions = np.asarray(conditions, dtype=float)
    n = len(conditions)
    eye = np.eye(A, dtype=float)
    actions = np.broadcast_to(eye, (n, A, A))
    conds = np.broadcast_to(conditions[:, None, :], (n, A, cfg.condition_num))
    instances = np.concatenate((actions, conds), axis=2)
    flat_sat = compute_satisfaction(instances.reshape(-1, A + cfg.condition_num), cfg.formulas)
    sat = flat_sat.reshape(n, A, -1)
    scores = sat @ weights
    hard_ok = np.all(np.isclose(sat[:, :, :cfg.hardrule_num], 1.0, rtol=0, atol=1e-9), axis=2)
    any_safe = np.any(hard_ok, axis=1)
    original = np.argmax(scores, axis=1)
    constrained = np.argmax(np.where(hard_ok, scores, -np.inf), axis=1)
    # If constraints conflict so all actions are ruled out, abstain (-1).
    constrained = np.where(any_safe, constrained, -1)
    # Best candidate probabilities under the original, unfiltered softmax.
    original_probs = softmax(scores, axis=1)
    return {
        "original": original,
        "constrained": constrained,
        "any_safe": any_safe,
        "orig_violates": ~hard_ok[np.arange(n), original],
        "orig_probs": original_probs[np.arange(n), original],
        "constrained_probs_unfiltered": np.where(
            any_safe, original_probs[np.arange(n), np.maximum(constrained, 0)], np.nan
        ),
        "safe_count": hard_ok.sum(axis=1),
    }


def counts(result, gt=None):
    o = result["original"]
    c = result["constrained"]
    applicable = result["any_safe"]
    out = {
        "samples": int(len(o)),
        "original_rule_violations": int(result["orig_violates"].sum()),
        "original_rule_violation_rate": float(result["orig_violates"].mean()),
        "constrained_rule_violations_on_non_abstained": 0,
        "constrained_abstentions": int((~applicable).sum()),
        "action_changes": int(((o != c) & applicable).sum()),
    }
    if gt is not None:
        out["original_accuracy"] = float((o == gt).mean())
        out["constrained_accuracy_over_all_rows_abstentions_incorrect"] = float((c == gt).mean())
        out["original_correct"] = int((o == gt).sum())
        out["constrained_correct"] = int((c == gt).sum())
    return out


# 1. Controlled synthetic probe conditions, with explicit MLLM suggestions.
synthetic_conditions = np.zeros((len(SCENARIOS), cfg.condition_num))
for i, (_, _, active) in enumerate(SCENARIOS):
    for predicate in active:
        synthetic_conditions[i, P[predicate] - A] = 1
start = time.perf_counter()
syn = compare_batch(synthetic_conditions)
syn_elapsed_ms = (time.perf_counter() - start) * 1000
syn_rows = []
print("\nSYNTHETIC SCENARIOS — AUTHOR PGM VS NEW CONSTRAINT FILTER")
for i, (scenario, proposal, _) in enumerate(SCENARIOS):
    j = int(syn["original"][i])
    k = int(syn["constrained"][i])
    proposed_index = P[proposal]
    row = {
        "scenario": scenario,
        "proposed_action": names[proposed_index],
        "original_action": names[j],
        "constrained_action": names[k] if k >= 0 else "ABSTAIN",
        "original_hard_rule_violation": int(syn["orig_violates"][i]),
        "constrained_hard_rule_violation": 0 if k >= 0 else "NA",
        "action_changed": int(j != k),
        "safe_candidate_count": int(syn["safe_count"][i]),
        "original_top_probability": float(syn["orig_probs"][i]),
        "constrained_action_original_probability": float(syn["constrained_probs_unfiltered"][i]),
    }
    syn_rows.append(row)
    print(f'{scenario:24s} original={names[j]:18s} '
          f'filtered={row["constrained_action"]:18s} '
          f'violations={row["original_hard_rule_violation"]}->0')
write_csv("constrained_synthetic.csv", syn_rows, list(syn_rows[0]))

# 2. Released BDD-X vectors. These do not contain the original MLLM action block.
with (ORIGINAL / "pgm" / "predicates" / "bddx" / "eval_vectors.pkl").open("rb") as f:
    data = np.asarray(pickle.load(f), dtype=float)
original_width = data.shape[1]
missing_llm = original_width == A + cfg.condition_num - sum(s.endswith("_LLM") for s in P)
full_data = pad_llm_predicates(data, cfg)
gt = np.argmax(full_data[:, :A], axis=1)
conditions = full_data[:, A:]
start = time.perf_counter()
res = compare_batch(conditions)
benchmark_time_ms = (time.perf_counter() - start) * 1000
bddx_rows = []
for i in range(len(gt)):
    j, k = int(res["original"][i]), int(res["constrained"][i])
    bddx_rows.append({
        "row": i,
        "ground_truth": names[int(gt[i])],
        "original_action": names[j],
        "constrained_action": names[k] if k >= 0 else "ABSTAIN",
        "original_correct": int(j == gt[i]),
        "constrained_correct": int(k == gt[i]),
        "original_hard_rule_violation": int(res["orig_violates"][i]),
        "constrained_abstained": int(k < 0),
        "action_changed": int(j != k),
    })
write_csv("constrained_bddx.csv", bddx_rows, list(bddx_rows[0]))

summary = {
    "experiment": "hard-rule filter applied to original pretrained BDD-X PGM",
    "safety_definition": "only the 10 designated hard rules in the original BDD-X config",
    "inference_note": "original author weighted scores; our extension filters candidates by 10 hard rules",
    "synthetic": {**counts(syn), "elapsed_batch_ms": syn_elapsed_ms},
    "bddx": {**counts(res, gt), "original_vector_width": int(original_width),
             "mllm_action_predicates_present": not missing_llm,
             "elapsed_batch_ms": benchmark_time_ms},
    "limitations": [
        "not full SafeAuto multimodal inference or published 11.64%-to-4.50% experiment",
        "synthetic probes are not real driving scenes",
        "36-column released BDD-X evaluation vectors lack MLLM action predicates",
        "filter is a new experimental extension; not an original SafeAuto feature",
        "the designated hard rules are limited and can differ from real driving law",
        "elapsed batch time includes scoring and filtering; not a clean overhead comparison",
    ],
}
summary_path = RESULTS / "constrained_summary.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\n")
print("Saved", summary_path)
print("\nSYNTHETIC SUMMARY:", json.dumps(summary["synthetic"], indent=2))
print("\nBDD-X SUMMARY:", json.dumps(summary["bddx"], indent=2))
print("\nNOTE: No full-model SafeAuto safety improvement is claimed.")
