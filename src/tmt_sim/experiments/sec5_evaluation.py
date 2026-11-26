"""Section 5 (TM-Training evaluation).

  python3 -m tmt_sim.experiments.sec5_evaluation              # Fig. 8, 9 (all workloads, Tier 1 = 12.5 %)
  python3 -m tmt_sim.experiments.sec5_evaluation --sweep      # Fig. 10, 11 (PaLM), Fig. 12 (all workloads)
  python3 -m tmt_sim.experiments.sec5_evaluation --batch2x    # Fig. 13
  python3 -m tmt_sim.experiments.sec5_evaluation --policy     # Fig. 14
  python3 -m tmt_sim.experiments.sec5_evaluation --lowbw      # Fig. 15
  python3 -m tmt_sim.experiments.sec5_evaluation --all
The csv files and printed tables also hold the Section 2 baselines.
"""
import argparse

from .common import LABELS, RATIOS, WORKLOADS, geomean, out_dir, sweep, write

NAME = 'sec5_evaluation'
MAIN_ARCHS = ['hbm_only', 'hor_off', 'hor_on', 'ver_off', 'ver_on', 'sentinel', 'autotm', 'deeptm', 'tm_training', 'ideal']
COLS = ['workload', 'arch', 'ratio', 'norm_perf_per_watt', 'norm_migration_ideal', 'norm_migration_total_data',
        'tflops', 'time_s', 'E_total_J', 'migration_GB', 'num_ssds', 'tier2_bw_scale', 'batch_scale']


def bars_at_default(tag, archs, ov=None, workloads=WORKLOADS, metric='norm_perf_per_watt'):
    rows = []
    for w in workloads:
        rows += sweep(w + '.yaml', archs, [25], ov, tag=tag)
    gm = []
    for a in archs:
        gm.append(dict(workload='GEOMEAN', arch=a, ratio=25,
                       norm_perf_per_watt=geomean([r['norm_perf_per_watt'] for r in rows if r['arch'] == a]),
                       norm_migration_ideal=geomean([r.get('norm_migration_ideal') for r in rows if r['arch'] == a]),
                       tflops=geomean([r['tflops'] for r in rows if r['arch'] == a])))
    return rows, gm


def fig8_9(args):
    rows, gm = bars_at_default('', MAIN_ARCHS)
    write(NAME, 'fig8_fig9.csv', rows + gm, COLS)
    series = [a for a in MAIN_ARCHS if a != 'hbm_only']
    table(rows + gm, 'Fig. 8 perf/W (norm. HBM-only)', 'norm_perf_per_watt', series)
    table(rows + gm, 'Fig. 9 migration (norm. Ideal)', 'norm_migration_ideal', series)


def fig10_11_12(args):
    archs = MAIN_ARCHS
    palm = sweep('palm_train.yaml', archs)
    write(NAME, 'fig10_fig11_palm.csv', palm, COLS)
    series = archs[1:]
    allrows = list(palm)
    for w in WORKLOADS:
        if w != 'palm_train':
            allrows += sweep(w + '.yaml', ['hbm_only', 'sentinel', 'autotm', 'deeptm', 'tm_training', 'ideal'])
    gm = []
    for a in archs:
        for x in RATIOS:
            vs = [r['tflops'] for r in allrows if r['arch'] == a and r['ratio'] == x]
            if len(vs) == len(WORKLOADS):
                gm.append(dict(workload='GEOMEAN', arch=a, ratio=x, tflops=geomean(vs)))
    write(NAME, 'fig12_throughput.csv', allrows + gm, COLS)
    for key, lab, rs in (('norm_perf_per_watt', 'Fig. 10 PaLM perf/W', palm),
                         ('norm_migration_total_data', 'Fig. 11 PaLM migration / data', palm),
                         ('tflops', 'Fig. 12 TFLOPS geomean', gm)):
        print(lab)
        print('  ' + ' ' * 16 + ' '.join(f'{x:>7d}:1' for x in RATIOS))
        for a in archs:
            vs = [r[key] for r in rs if r['arch'] == a]
            if vs:
                print(f'  {a:16s}' + ' '.join(f'{v:9.3f}' for v in vs))


def fig13(args):
    rows, gm = bars_at_default('_batch2x', MAIN_ARCHS, dict(batch_scale=2))
    write(NAME, 'fig13_batch2x.csv', rows + gm, COLS)
    series = [a for a in MAIN_ARCHS if a != 'hbm_only']
    table(rows + gm, 'Fig. 13 perf/W (batch x2)', 'norm_perf_per_watt', series)


def fig14(args):
    archs = ['hbm_only', 'tm_training', 'tm_training_off', 'ideal']
    rows, gm = bars_at_default('_policy', archs)
    write(NAME, 'fig14_policy.csv', rows + gm, COLS)
    series = archs[1:]
    table(rows + gm, 'Fig. 14 perf/W', 'norm_perf_per_watt', series)


def fig15(args):
    rows, gm = bars_at_default('_lowbw', MAIN_ARCHS, dict(tier2_bw_scale=0.5))
    write(NAME, 'fig15_lowbw.csv', rows + gm, COLS)
    series = [a for a in MAIN_ARCHS if a != 'hbm_only']
    table(rows + gm, 'Fig. 15 perf/W (Tier 2 BW / 2)', 'norm_perf_per_watt', series)


def table(rows, title, key, series):
    print(title)
    wl = []
    for r in rows:
        if r['workload'] not in wl:
            wl.append(r['workload'])
    print('  ' + ' ' * 16 + ' '.join(f'{LABELS.get(w, w):>11s}' for w in wl))
    for a in series:
        vals = []
        for w in wl:
            v = [r.get(key) for r in rows if r['workload'] == w and r['arch'] == a]
            vals.append(v[0] if v and v[0] is not None else float('nan'))
        print(f'  {a:16s}' + ' '.join(f'{v:11.3f}' for v in vals))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for f in ('sweep', 'batch2x', 'policy', 'lowbw', 'all'):
        ap.add_argument('--' + f, action='store_true')
    args = ap.parse_args(argv)
    sel = [f for f in ('sweep', 'batch2x', 'policy', 'lowbw') if getattr(args, f)]
    if args.all:
        sel = ['main', 'sweep', 'batch2x', 'policy', 'lowbw']
    elif not sel:
        sel = ['main']
    fns = dict(main=fig8_9, sweep=fig10_11_12, batch2x=fig13, policy=fig14, lowbw=fig15)
    for s in sel:
        fns[s](args)
    print('->', out_dir(NAME))


if __name__ == '__main__':
    main()
