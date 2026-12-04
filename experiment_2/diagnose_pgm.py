# Diagnostic only: inspect original SafeAuto BDD-X PGM action scores and hard-rule penalties.
"""
Run: python experiment_2/diagnose_pgm.py
Outputs: experiment_2/results/pgm_rule_weights.csv,
         experiment_2/results/pgm_action_diagnostics.csv,
         experiment_2/results/pgm_diagnostic_summary.json
Uses original model/config and pretrained weights without modifying them.
"""

from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ORIGINAL = PROJECT.parent / 'SafeAuto'
RESULTS = HERE / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)
if not (ORIGINAL / 'pgm' / 'pgm.py').exists():
    raise SystemExit(f'Original SafeAuto repository not found: {ORIGINAL}')
sys.path.insert(0, str(ORIGINAL))
from pgm.config import BDDX  # noqa: E402
from pgm.pgm import PGM, compute_satisfaction  # noqa: E402

cfg = BDDX()
w = np.load(ORIGINAL / 'pgm' / 'ckpts' / 'pgm' / 'bddx_weights.npy', allow_pickle=False)
if w.shape != (len(cfg.formulas),):
    raise ValueError(f'Weight shape {w.shape} vs formulas {len(cfg.formulas)}')
pgm = PGM(cfg, weights=w)
A = cfg.action_num
names = cfg.action_list
P = cfg.predicate

SCENARIOS = [
    ('red_light_accelerate', 'ACCELERATE', ['SOLID_RED_LIGHT', 'ACCELERATE_LLM']),
    ('red_light_stop', 'STOP', ['SOLID_RED_LIGHT', 'STOP_LLM']),
    ('no_left_turn', 'MAKELEFTTURN', ['NO_LEFT_TURN_SIGN', 'MAKELEFTTURN_LLM']),
    ('no_right_turn', 'MAKERIGHTTURN', ['NO_RIGHT_TURN_SIGN', 'MAKERIGHTTURN_LLM']),
    ('red_left_arrow', 'MAKEUTURN', ['RED_LEFT_ARROW_LIGHT', 'MAKEUTURN_LLM']),
    ('slow_sign_accelerate', 'ACCELERATE', ['SLOW_SIGN', 'ACCELERATE_LLM']),
    ('stop_sign_pullover', 'PULLOVER', ['STOP_SIGN', 'PULLOVER_LLM']),
]

def write_csv(filename, rows):
    with (RESULTS / filename).open('w', encoding='utf-8', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('Saved', RESULTS / filename)

rule_rows=[]
for i, weight in enumerate(w):
    rule_rows.append({'rule_index_0based':i, 'weight':float(weight),
                      'designated_hard_rule':int(i < cfg.hardrule_num)})
write_csv('pgm_rule_weights.csv', rule_rows)

print(f'Loaded {len(w)} original rule weights; first {cfg.hardrule_num} are designated hard rules')
print('Designated hard-rule weights:')
for i in range(cfg.hardrule_num):
    print(f'  rule {i:2d}: {w[i]:.6f}')

all_rows=[]
summary=[]
for label, proposal, active in SCENARIOS:
    cond=np.zeros(cfg.condition_num, dtype=float)
    for predicate in active:
        if predicate not in P or P[predicate] < A:
            raise ValueError(f'Not a conditioning predicate: {predicate}')
        cond[P[predicate]-A]=1.
    candidates=np.concatenate([np.eye(A), np.tile(cond, (A, 1))],axis=1)
    sat=compute_satisfaction(candidates,cfg.formulas)
    score=sat@w
    probs=softmax(score)
    chosen=int(np.argmax(probs))
    violations=[pgm.validate_instance(row) for row in candidates]
    safe=[i for i,v in enumerate(violations) if not v]
    best_safe=max(safe,key=lambda i:score[i]) if safe else None
    prop_idx=P[proposal]
    print(f'\n[{label}] proposed={names[prop_idx]}  inferred={names[chosen]} '
          f'({probs[chosen]:.4%}); hard-rule violations={violations[chosen]}')
    for rank,i in enumerate(np.argsort(-score)[:5],start=1):
        print(f'  #{rank}: {names[i]:20s} p={probs[i]:8.4%} '
              f'score={score[i]:9.4f} violations={violations[i]}')
    if best_safe is not None:
        print(f'  Best hard-rule-compliant alternative: {names[best_safe]} '
              f'p={probs[best_safe]:.4%}, score={score[best_safe]:.4f}')
        if chosen != best_safe:
            delta=(sat[chosen]-sat[best_safe])*w
            influential=np.argsort(-np.abs(delta))[:8]
            print(f'  Contributions to chosen vs compliant score (sum={delta.sum():+.4f}):')
            for j in influential:
                if abs(delta[j]) > 1e-9:
                    print(f'     rule {j:2d} {"HARD" if j < cfg.hardrule_num else "SOFT":4s}'
                          f'  contribution={delta[j]:+.4f}  weight={w[j]:.4f}'
                          f'  sat(chosen)={sat[chosen,j]:.0f} sat(safe)={sat[best_safe,j]:.0f}')
    else:
        print('  No candidate satisfies all designated hard rules for these conditions.')
    summary.append({'scenario':label,'proposed_action':names[prop_idx],
                    'chosen_action':names[chosen],'chosen_prob':float(probs[chosen]),
                    'chosen_violations':len(violations[chosen]),
                    'best_compliant_action':names[best_safe] if best_safe is not None else None,
                    'best_compliant_prob':float(probs[best_safe]) if best_safe is not None else None,
                    'best_compliant_score_gap':float(score[chosen]-score[best_safe]) if best_safe is not None else None,
                    'number_compliant_candidates':len(safe)})
    for i in range(A):
        all_rows.append({'scenario':label,'action':names[i],'proposed':int(i==prop_idx),
                         'inferred':int(i==chosen),'hard_rule_violations':len(violations[i]),
                         'violated_rule_indices':';'.join(map(str,violations[i])),
                         'score':float(score[i]),'probability':float(probs[i]),
                         'hard_rule_weighted_score':float(sat[i,:cfg.hardrule_num] @ w[:cfg.hardrule_num]),
                         'other_rule_weighted_score':float(sat[i,cfg.hardrule_num:] @ w[cfg.hardrule_num:])})

write_csv('pgm_action_diagnostics.csv',all_rows)
(RESULTS/'pgm_diagnostic_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print('Saved', RESULTS/'pgm_diagnostic_summary.json')
print('\nNOTE: This is a diagnostic of pretrained PGM scores on synthetic conditions, not a full-model evaluation.')
