"""Shared helpers for the figure scripts."""
import math
import os

from ..core import report
from ..core.config import OUTPUT_DIR
from ..run import run_experiment

RATIOS = [150, 125, 100, 75, 50, 25, 10, 5]          # Tier 1 size : model size (paper x-axis), X:1 = X/200
WORKLOADS = ['bert_train', 't5_train', 'chinchilla_train', 'gpt3_train', 'palm_train']
LABELS = {'bert_train': 'BERT-Large', 't5_train': 'T5', 'chinchilla_train': 'Chinchilla', 'gpt3_train': 'GPT-3',
          'palm_train': 'PaLM'}
ARCH_LABELS = {'hbm_only': 'HBM-only', 'hor_off': 'Hor_Off', 'hor_on': 'Hor_On', 'ver_off': 'Ver_Off',
               'ver_on': 'Ver_On', 'sentinel': 'Sentinel', 'autotm': 'AutoTM', 'deeptm': 'DeepTM',
               'tm_training': 'TM-Training', 'tm_training_off': 'TM-Training_Off',
               'ideal': 'Ideal'}


def out_dir(name):
    d = os.path.join(OUTPUT_DIR, 'total_results', name)
    os.makedirs(d, exist_ok=True)
    return d


def sweep(exp, archs, ratios=RATIOS, ov=None, tag=''):
    rows, _ = run_experiment(exp, archs, [r / 200 for r in ratios], ov or {}, tag=tag, verbose=False)
    for r in rows:
        r['ratio'] = round(r['tier1_ratio'] * 200)
        r['workload'] = exp.replace('.yaml', '')
    return rows


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float('nan')


def write(name, fname, rows, cols):
    path = os.path.join(out_dir(name), fname)
    report.write_csv(path, rows, cols)
    return path
