"""Command line interface (run from `src/`).

  python3 -m tmt_sim.run run palm_train.yaml [--archs A ..] [--tier1 R ..] [--ssds N] [--bw-scale X]
                                             [--batch-scale K] [--timeline]
  python3 -m tmt_sim.run build palm_train.yaml          # op graph, data sizes, topology csv, op_costs.csv
  python3 -m tmt_sim.run tensor-rules                   # data-size comparison against Table 3
  python3 -m tmt_sim.run validate-scalesim palm_train.yaml
"""
import argparse
import os

from .core import report
from .core.config import TENSOR_RULES, Config
from .core.simulate import ARCHS, Prepared, simulate

PAPER_ITER_BYTES = {'palm_train': 3.1e12, 'gpt3_train': 3.3e12, 'chinchilla_train': 1.5e12,
                    't5_train': 316e9, 'bert_train': 86e9}          # Table 3 "data size per iteration"


def overrides(args):
    ov = {}
    if getattr(args, 'ssds', None):
        ov['num_ssds'] = args.ssds
    if getattr(args, 'bw_scale', None):
        ov['tier2_bw_scale'] = args.bw_scale
    if getattr(args, 'batch_scale', None):
        ov['batch_scale'] = args.batch_scale
    if getattr(args, 'gemm_split', None):
        ov['gemm_split'] = args.gemm_split
    if getattr(args, 'tensor_rules', None):
        ov['tensor_rules'] = args.tensor_rules
    return ov


def run_experiment(exp, archs=None, tier1=None, ov=None, tag='', timeline=False, verbose=True):
    base = Config(exp, ov or {})
    archs = archs or base.archs
    if 'hbm_only' not in archs:
        archs = ['hbm_only'] + list(archs)
    prep = Prepared(base)
    rows, all_eng = [], {}
    for r in (tier1 or [base.tier1_ratio]):
        cfg = base.copy_with(tier1_ratio=r)
        if verbose:
            print(f'[{cfg.name}] tier1_ratio={r} ({r * 200:g}:1), ssds={cfg.num_ssds}, '
                  f'tier2_bw_scale={cfg.tier2_bw_scale}, batch_scale={cfg.batch_scale}')
        rs, engs, prep = simulate(cfg, archs, prepared=prep, verbose=verbose, keep_engines=timeline)
        rows += rs
        for a, e in engs.items():
            all_eng[(a, r)] = e
    report.normalize(rows)
    out = base.out_dir('total_results')
    extras = {}
    tm = [e for (a, r), e in all_eng.items() if a == 'tm_training']
    if tm:
        pol = tm[0].policy
        data = [dict(label=k, op=pol.rtm.entries[k]['op'], Tc_us=pol.rtm.entries[k]['Tc'] * 1e6,
                     Tr_us=pol.rtm.entries[k]['Tr'] * 1e6, D_MB=pol.rtm.entries[k]['D'] / 1e6,
                     N=pol.rtm.entries[k]['N'], r_approx=v[0], r_final=v[1]) for k, v in pol.ratio_info.items()]
        extras[f'split_ratios{tag}.csv'] = (['label', 'op', 'Tc_us', 'Tr_us', 'D_MB', 'N', 'r_approx', 'r_final'], data)
    for (a, r), e in all_eng.items():
        extras[f'timeline_{a}_t1-{r:g}{tag}.csv'] = (report.TIMELINE_COLS, report.timeline_rows(e))
    report.write_all(out, rows, extras, tag)
    sizes = [dict(r, iteration_TB=prep.data_bytes / 1e12) for r in prep.size_rows]
    report.write_csv(os.path.join(out, 'data_sizes.csv'), sizes,
                     ['layer_type', 'count', 'fwd_GB', 'bwd_GB', 'unit_GB', 'iteration_TB'])
    if verbose:
        print(f'results -> {out}/summary{tag}.csv')
        for row in rows:
            print(f"  {row['arch']:16s} {row['tier1_ratio']:<6g} perf/W(norm)={row.get('norm_perf_per_watt', 0):.3f} "
                  f"TFLOPS={row['tflops']:6.1f} migration/data={row['norm_migration_total_data']:.3f}")
    return rows, prep


def cmd_build(args):
    cfg = Config(args.exp, overrides(args))
    p = Prepared(cfg)
    print(f'{cfg.name}: {len(p.graph.ops)} ops, {len(p.graph.tensors)} tensors, gemm_split={cfg.gemm_split}, '
          f'tensor_rules={cfg.tensor_rules_name}, chip_batch={cfg.chip_batch}')
    for r in p.size_rows:
        print(f"  {r['layer_type']} x{r['count']}: fwd {r['fwd_GB']:.2f} GB, bwd {r['bwd_GB']:.2f} GB, "
              f"unit {r['unit_GB']:.2f} GB")
    print(f'  iteration data {p.data_bytes / 1e12:.3f} TB, FLOPs/iteration {p.flops:.3e}')
    print(f'  topology  -> {p.topology}')
    print(f"  op costs  -> {os.path.join(cfg.out_dir('scalesim_results'), 'op_costs.csv')}")


def cmd_tensor_rules(args):
    exps = args.exps or list(PAPER_ITER_BYTES)
    rows = []
    for exp in exps:
        for split in ('pathways', 'megatron'):
            for rule in TENSOR_RULES:
                try:
                    cfg = Config(exp + '.yaml', dict(gemm_split=split, tensor_rules=rule))
                    p = Prepared(cfg)
                except AssertionError:
                    continue
                ref = PAPER_ITER_BYTES.get(exp)
                sz = ' '.join(f"{r['layer_type']}:{r['fwd_GB']:.2f}/{r['bwd_GB']:.2f}" for r in p.size_rows)
                err = abs(p.data_bytes - ref) / ref * 100 if ref else float('nan')
                rows.append(dict(exp=exp, gemm_split=split, rule=rule, fwd_bwd_GB=sz,
                                 iteration_TB=p.data_bytes / 1e12, paper_TB=(ref or 0) / 1e12, err_pct=err))
                print(f'{exp:17s} {split:9s} {rule:15s} {sz:32s} iter={p.data_bytes / 1e12:.3f} TB '
                      f'(paper {(ref or 0) / 1e12:.3f}) err={err:5.1f}%')
    out = os.path.join(os.path.dirname(Config(exps[0] + '.yaml').out_dir('total_results')), 'tensor_rules.csv')
    report.write_csv(out, rows, list(rows[0].keys()))
    print('->', out)


def cmd_validate(args):
    from .core.scalesim_runner import analytical_cost, scalesim_costs, write_topology
    cfg = Config(args.exp)
    p = Prepared(cfg)
    shapes = {}
    for op in p.graph.ops:
        if op.is_gemm:
            shapes.setdefault((op.M, op.K, op.N), op.otype)
    # scale big shapes down (keep the per-pod tiling structure) so SCALE-Sim finishes quickly
    small = []
    for (M, K, N), t in shapes.items():
        f = 1
        while (M // f) * (K // f) + (K // f) * (N // f) > args.max_elems and f < 64:
            f *= 2
        small.append((f'{t}_{M}x{K}x{N}_div{f}', max(1, M // f), max(1, K // f), max(1, N // f)))
    d = cfg.out_dir('scalesim_results', 'validate')
    tf = os.path.join(d, 'validate_topology.csv')
    write_topology(tf, small)
    res = scalesim_costs(cfg.scalesim_cfg, tf, cfg.pod_grid, cycle_accurate=True)
    rows = []
    for (name, M, K, N), r in zip(small, res):
        a = analytical_cost(M, K, N, cfg.array_rows, cfg.array_cols, cfg.pod_grid)
        row = dict(shape=name, M=M, K=K, N=N, analytical_cycles=a.cycles, scalesim_cycles=r['cycles'],
                   scalesim_cycle_accurate_pod0=r['cycles_ca'],
                   err_cycles_pct=(a.cycles - r['cycles']) / r['cycles'] * 100,
                   err_vs_cycle_accurate_pct=(a.cycles - r['cycles_ca']) / r['cycles_ca'] * 100,
                   err_ifmap_sram_pct=(a.ifmap_sram - r['ifmap_sram']) / max(1, r['ifmap_sram']) * 100,
                   err_filter_sram_pct=(a.filter_sram - r['filter_sram']) / max(1, r['filter_sram']) * 100,
                   err_ofmap_sram_pct=(a.ofmap_sram - r['ofmap_sram']) / max(1, r['ofmap_sram']) * 100)
        rows.append(row)
        print(f"{name:40s} cycles ana={a.cycles:9.0f} ss={r['cycles']:9.0f} ca={r['cycles_ca']:9.0f} "
              f"err={row['err_cycles_pct']:+.2f}% / {row['err_vs_cycle_accurate_pct']:+.2f}%  "
              f"sram err={row['err_ifmap_sram_pct']:+.2f}/{row['err_filter_sram_pct']:+.2f}/{row['err_ofmap_sram_pct']:+.2f}%")
    out = os.path.join(d, 'validate.csv')
    report.write_csv(out, rows, list(rows[0].keys()))
    print('->', out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='tmt_sim.run')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('exp')
    r.add_argument('--archs', nargs='+', choices=list(ARCHS))
    r.add_argument('--tier1', nargs='+', type=float, help='Tier 1 fraction(s) of the total memory (25:1 = 0.125)')
    r.add_argument('--ssds', type=int)
    r.add_argument('--bw-scale', type=float, dest='bw_scale')
    r.add_argument('--batch-scale', type=int, dest='batch_scale')
    r.add_argument('--gemm-split', choices=['pathways', 'megatron'], dest='gemm_split')
    r.add_argument('--tensor-rules', choices=list(TENSOR_RULES), dest='tensor_rules')
    r.add_argument('--tag', default='')
    r.add_argument('--timeline', action='store_true', help='write per-op timelines')
    b = sub.add_parser('build')
    b.add_argument('exp')
    t = sub.add_parser('tensor-rules')
    t.add_argument('exps', nargs='*')
    v = sub.add_parser('validate-scalesim')
    v.add_argument('exp')
    v.add_argument('--max-elems', type=int, default=400_000, dest='max_elems')
    args = ap.parse_args(argv)
    if args.cmd == 'run':
        run_experiment(args.exp, args.archs, args.tier1, overrides(args), args.tag, args.timeline)
    elif args.cmd == 'build':
        cmd_build(args)
    elif args.cmd == 'tensor-rules':
        cmd_tensor_rules(args)
    elif args.cmd == 'validate-scalesim':
        cmd_validate(args)


if __name__ == '__main__':
    main()
