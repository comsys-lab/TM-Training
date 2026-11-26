"""Section 2: Fig. 2 (energy efficiency), Fig. 3 (data migration), Fig. 4 (energy breakdown) vs the Tier 1 ratio.

  python3 -m tmt_sim.experiments.sec2_motivation [experiment.yaml]      (default: palm_train.yaml)
"""
import sys

from .common import RATIOS, out_dir, sweep, write

ARCHS = ['hbm_only', 'hor_off', 'hor_on', 'ver_off', 'ver_on']


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    exp = (argv[0] if argv else 'palm_train.yaml').replace('.yaml', '')
    name = 'sec2_motivation'
    rows = sweep(exp + '.yaml', ARCHS)
    d = out_dir(name)
    cols = ['workload', 'arch', 'ratio', 'norm_perf_per_watt', 'norm_migration_total_data', 'tflops', 'time_s',
            'E_total_J', 'migration_GB']
    write(name, f'fig2_fig3_{exp}.csv', rows, cols)
    erows = []
    for r in rows:
        e = r['_energy']
        erows.append(dict(workload=exp, arch=r['arch'], ratio=r['ratio'],
                          tier1_tier2=e.get('norm_E_migration', 0), offchip_onchip=e.get('norm_E_offchip_onchip', 0),
                          static=e.get('norm_E_offchip_static', 0), total_offchip=e.get('norm_E_offchip', 0)))
    write(name, f'fig4_{exp}.csv', erows, list(erows[0].keys()))
    series = ARCHS[1:]
    print(f'{"arch":10s} ' + ' '.join(f'{x:>6d}:1' for x in RATIOS))
    for key, lab in (('norm_perf_per_watt', 'perf/W'), ('norm_migration_total_data', 'migration')):
        print(lab)
        for a in series:
            vs = [r[key] for r in rows if r['arch'] == a]
            print(f'  {a:10s} ' + ' '.join(f'{v:8.3f}' for v in vs))
    print('->', d)


if __name__ == '__main__':
    main()
