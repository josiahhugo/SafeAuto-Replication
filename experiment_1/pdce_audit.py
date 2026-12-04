# SafeAuto PDCE component audit using unmodified extracted author methods
# A component-level syntehtic test, not a BDD-X model reproduction

import ast
import csv
import pathlib
import types
import numpy as np
import torch
from scipy.stats import norm

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
SOURCE = SCRIPT_DIR.parent / 'SafeAuto' / 'llava' / 'model' / 'language_model' / 'llava_llama.py'
if not SOURCE.is_file():
    raise SystemExit(f'Original SafeAuto source not found at: {SOURCE}')

tree = ast.parse(SOURCE.read_text())
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LlavaLlamaForCausalLM')
methods = [n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name in ('get_kl_weight','calculate_probabilities')]
if len(methods) != 2:
    raise SystemExit('Could not locate both original SafeAuto PDCE methods.')
module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
namespace = {'torch': torch, 'np': np, 'norm': norm}
exec(compile(module, str(SOURCE), 'exec'), namespace)

class Audit:
    pass

audit = Audit()
for name in ('get_kl_weight', 'calculate_probabilities'):
    setattr(audit, name, types.MethodType(namespace[name], audit))
audit.max_step = None
audit.final_sigma = None
audit.global_step = 0
audit.token2digit = {i: str(i) for i in range(10)}
audit.token2digit[10] = '.'

# Spaces encoded as token 11. This artificial tokenizer avoids needing an MLLM checkpoint.
def tokens(s):
    return torch.tensor([10 if c == '.' else 11 if c == ' ' else int(c) for c in s], dtype=torch.long)

rows = []
for sigma in (0.01, 0.15, 0.35, 1.0):
    audit.init_sigma = sigma
    for number in ('12.46', '08.100'):
        dists = np.asarray(audit.calculate_probabilities(number), dtype=np.float64)
        row_sums = dists.sum(axis=1)
        true_digits = [int(c) for c in number if c.isdigit()]
        true_prob = [float(dists[i, d]) for i, d in enumerate(true_digits)]
        record = dict(test='distribution', case=number, sigma=sigma,
                      result='ok' if np.isfinite(dists).all() else 'nonfinite',
                      count=len(dists), first_mass=float(row_sums[0]),
                      last_mass=float(row_sums[-1]),
                      true_digit_mass_first=true_prob[0],
                      true_digit_mass_last=true_prob[-1])
        rows.append(record)
        print(f"sigma={sigma:<4} number={number:<7} finite={record['result']:<9} "
              f"digit_masses={[round(x, 6) for x in row_sums]}")

print('\nNumerical recognition (original author method):')
audit.init_sigma = 0.35
for number in ('12.46 ', '12.46', '7 ', '7', '12.4 ', '12.4'):
    try:
        mask, targets, weights = audit.get_kl_weight(tokens(number))
        result = f'identified {int(mask.sum())} digit tokens'
        rows.append(dict(test='recognition', case=repr(number), sigma=0.35,
                         result='ok', count=int(mask.sum())))
    except Exception as exc:
        result = f'{type(exc).__name__}: {str(exc)[:120]}'
        rows.append(dict(test='recognition', case=repr(number), sigma=0.35,
                         result=result))
    print(f'{number!r:<10} {result}')

output = SCRIPT_DIR / 'pdce_audit_results.csv'
cols = ['test','case','sigma','result','count','first_mass','last_mass',
        'true_digit_mass_first','true_digit_mass_last']
with output.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=cols)
    writer.writeheader()
    writer.writerows(rows)
print(f'\nSaved {output.resolve()}')
print('Interpretation: synthetic component audit ONLY; no model trained or BDD-X evaluated.')
