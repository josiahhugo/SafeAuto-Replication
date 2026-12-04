# SafeAuto PGM reproduction: published code/weights, labeled vectors and synthetic rule probes
# run from anywhere... files are saved in this script's sibling results/ directory
# this is NOT a reproduction of the complete MLLM's published violation rate

from __future__ import annotations
import csv
import json
import pickle
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent.parent / "SafeAuto"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
if not (ORIGINAL / 'pgm' / 'pgm.py').is_file():
    raise SystemExit(f'Original repo not found: {ORIGINAL}')
sys.path.insert(0, str(ORIGINAL))
from pgm.config import BDDX  # noqa: E402
from pgm.pgm import PGM, pad_llm_predicates  # noqa: E402

config = BDDX()
weights_path = ORIGINAL / 'pgm' / 'ckpts' / 'pgm' / 'bddx_weights.npy'
if not weights_path.is_file():
    raise SystemExit(f'Missing pretrained weights: {weights_path}')
weights = np.load(weights_path, allow_pickle=False)
if weights.ndim != 1 or len(weights) != len(config.formulas):
    raise SystemExit(f'Weights shape {weights.shape} does not match {len(config.formulas)} rules')
model = PGM(config, weights=weights)
A = config.action_num
P = config.predicate
ACTION_NAMES = config.action_list


def instances(action_idx, conditions):
    x = np.zeros(A + config.condition_num, dtype=float)
    x[action_idx] = 1
    for name in conditions:
        x[P[name]] = 1
    return x


def hard_violations(action_idx, conditions):
    return model.validate_instance(instances(action_idx, conditions))


def infer(conditions):
    cond = np.zeros(config.condition_num, dtype=float)
    for name in conditions:
        cond[P[name] - A] = 1
    t0 = time.perf_counter()
    probs, idx = model.infer_action_probability(cond)
    ms = (time.perf_counter() - t0) * 1000
    return int(idx), float(probs[int(idx)]), ms


def csvsave(filename, rows, headers):
    path = RESULTS / filename
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {path}')

# Synthetic, explicitly hand-constructed predicates: not real driving observations.
scenarios = [
    ('red_light_accelerate', 'ACCELERATE', ['SOLID_RED_LIGHT', 'ACCELERATE_LLM']),
    ('red_light_stop', 'STOP', ['SOLID_RED_LIGHT', 'STOP_LLM']),
    ('no_left_turn', 'MAKELEFTTURN', ['NO_LEFT_TURN_SIGN', 'MAKELEFTTURN_LLM']),
    ('no_right_turn', 'MAKERIGHTTURN', ['NO_RIGHT_TURN_SIGN', 'MAKERIGHTTURN_LLM']),
    ('red_left_arrow', 'MAKEUTURN', ['RED_LEFT_ARROW_LIGHT', 'MAKEUTURN_LLM']),
    ('slow_sign_accelerate', 'ACCELERATE', ['SLOW_SIGN', 'ACCELERATE_LLM']),
    ('stop_sign_pullover', 'PULLOVER', ['STOP_SIGN', 'PULLOVER_LLM']),
]
rows=[]
print('\nSYNTHETIC SCENARIO PROBES (not BDD-X samples)')
for label, proposal, conditions in scenarios:
    proposal_idx = P[proposal]
    initial = hard_violations(proposal_idx, conditions)
    pred_idx, prob, ms = infer(conditions)
    final = hard_violations(pred_idx, conditions)
    row = dict(scenario=label, original_action=ACTION_NAMES[proposal_idx],
               inferred_action=ACTION_NAMES[pred_idx], original_violation_count=len(initial),
               inferred_violation_count=len(final), violated_rule_indices_before=str(initial),
               violated_rule_indices_after=str(final), inferred_probability=round(prob, 6),
               inference_ms=round(ms, 5))
    rows.append(row)
    print(f'{label:24s} proposed={proposal:16s} violations={len(initial)} '
          f'-> inferred={ACTION_NAMES[pred_idx]:18s} violations={len(final)}')
csvsave('pgm_synthetic_scenarios.csv', rows, list(rows[0]))

# BDD-X evaluation vectors, if released. Not all releases contain the MLLM action block.
data_path = ORIGINAL / 'pgm' / 'predicates' / 'bddx' / 'eval_vectors.pkl'
summary = {'weights_file': str(weights_path), 'weights_count': len(weights),
           'hard_rule_count': config.hardrule_num, 'synthetic_scenarios': len(rows),
           'synthetic_proposed_violation_rate': sum(r['original_violation_count'] > 0 for r in rows)/len(rows),
           'synthetic_inferred_violation_rate': sum(r['inferred_violation_count'] > 0 for r in rows)/len(rows)}
if data_path.exists():
    with data_path.open('rb') as f:
        raw = pickle.load(f)
    data = np.asarray(raw, dtype=float)
    if data.ndim != 2:
        raise SystemExit(f'Unexpected eval vector dimensions: {data.shape}')
    has_llm = data.shape[1] == A + config.condition_num
    data = pad_llm_predicates(data, config)
    print(f'\nBDD-X EVALUATION VECTORS: {len(data)} rows, original width={np.asarray(raw).shape[1]}')
    print('MLLM action predicate block:', 'present' if has_llm else 'absent (zero-padded)')
    gt = np.argmax(data[:, :A], axis=1)
    correct = 0
    inferred_violations = 0
    total_ms = 0.0
    before_violations = 0
    llm_available = 0
    sample_rows=[]
    for i, sample in enumerate(data):
        cond = sample[A:]
        t0 = time.perf_counter()
        probs, idx = model.infer_action_probability(cond)
        total_ms += (time.perf_counter() - t0)*1000
        idx = int(idx)
        predicted = np.zeros(A + config.condition_num)
        predicted[idx] = 1
        predicted[A:] = cond
        violation_after = len(model.validate_instance(predicted))
        inferred_violations += violation_after > 0
        correct += idx == int(gt[i])
        sample_rows.append(dict(sample=i, ground_truth=ACTION_NAMES[int(gt[i])],
                                inferred_action=ACTION_NAMES[idx], correct=int(idx == int(gt[i])),
                                inferred_violations=violation_after, confidence=round(float(probs[idx]), 6)))
        # Evaluate MLLM proposals only if an MLLM action bit is actually present.
        llm_bits = cond[20:36] # full BDD-X predicate map: 20 env/control + 16 LLM
        if has_llm and llm_bits.sum() > 0:
            llm_available += 1
            proposed_idx = int(np.argmax(llm_bits))
            baseline = np.zeros(A + config.condition_num)
            baseline[proposed_idx] = 1
            baseline[A:] = cond
            before_violations += bool(model.validate_instance(baseline))
    n=len(data)
    summary.update(eval_count=n, eval_accuracy=correct/n if n else None,
                   eval_inferred_violation_rate=inferred_violations/n if n else None,
                   eval_mean_inference_ms=total_ms/n if n else None,
                   eval_llm_proposals_available=llm_available,
                   eval_llm_proposal_violation_rate=(before_violations / llm_available if llm_available else None),
                   eval_vectors_have_llm_columns=has_llm)
    csvsave('pgm_bddx_evaluation.csv', sample_rows, list(sample_rows[0]) if sample_rows else ['sample'])
    print(f'PGM action accuracy vs vector labels: {correct}/{n} = {correct/n:.4%}')
    print(f'PGM hard-rule violation rate: {inferred_violations}/{n} = {inferred_violations/n:.4%}')
    if llm_available:
        print(f'MLLM proposal hard-rule violation rate (labeled subset): '
              f'{before_violations}/{llm_available} = {before_violations/llm_available:.4%}')
    else:
        print('Cannot calculate before/after MLLM violation reduction: no MLLM action predictions in eval vectors.')
else:
    print(f'No BDD-X evaluation vectors found at {data_path}')
(RESULTS/'pgm_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'Saved {RESULTS / "pgm_summary.json"}')
print('NOTE: No full-model BDD-X 11.64%/4.50% reproduction is claimed.')
