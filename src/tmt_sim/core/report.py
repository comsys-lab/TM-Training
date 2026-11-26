"""Result rows and CSV output (output_files/total_results/<exp>/)."""
import csv
import os

SUMMARY_COLS = ['arch', 'tier1_ratio', 'tier1_GB', 'num_ssds', 'tier2_bw_scale', 'batch_scale',
                'time_s', 'tflops', 'stall_s', 'E_total_J', 'perf_per_watt_GFLOPS_W', 'norm_perf_per_watt',
                'migration_GB', 'promoted_GB', 'demoted_GB', 'norm_migration_total_data', 'norm_migration_ideal',
                't1_rd_GB', 't1_wr_GB', 't2_rd_GB', 't2_wr_GB', 'kept_cmem_GB', 't2_overflow_GB']
ENERGY_COLS = ['arch', 'tier1_ratio', 'E_migration', 'E_offchip_onchip', 'E_offchip_static', 'E_offchip', 'E_onchip',
               'E_total', 'E_tier1', 'E_tier2', 'norm_E_migration', 'norm_E_offchip_onchip', 'norm_E_offchip_static',
               'norm_E_offchip']


def result_row(cfg, arch, total, en, data_bytes):
    s = total['stats']
    GB = 1e9
    mig = s['promoted'] + s['demoted']
    return dict(arch=arch, tier1_ratio=cfg.tier1_ratio, tier1_GB=cfg.tier1_capacity / (1 << 30),
                num_ssds=cfg.num_ssds, tier2_bw_scale=cfg.tier2_bw_scale, batch_scale=cfg.batch_scale,
                time_s=total['time'], tflops=total['flops'] / total['time'] / 1e12, stall_s=total['stall'],
                E_total_J=en['E_total'], perf_per_watt_GFLOPS_W=total['flops'] / en['E_total'] / 1e9,
                migration_GB=mig / GB, promoted_GB=s['promoted'] / GB, demoted_GB=s['demoted'] / GB,
                norm_migration_total_data=mig / data_bytes,
                t1_rd_GB=(s['t1_rd'] + s['mig_t1_rd']) / GB, t1_wr_GB=(s['t1_wr'] + s['mig_t1_wr']) / GB,
                t2_rd_GB=(s['t2_rd'] + s['mig_t2_rd']) / GB, t2_wr_GB=(s['t2_wr'] + s['mig_t2_wr']) / GB,
                kept_cmem_GB=s['kept_cmem'] / GB, t2_overflow_GB=s['t2_overflow'] / GB,
                _energy=en)


def normalize(rows):
    """norm_perf_per_watt vs hbm_only, norm_migration_ideal vs ideal, energy breakdown vs hbm_only E_offchip,
    within each (tier1_ratio, ssds, bw, batch) group."""
    groups = {}
    for r in rows:
        groups.setdefault((r['num_ssds'], r['tier2_bw_scale'], r['batch_scale']), []).append(r)
    for rs in groups.values():
        hbm = [r for r in rs if r['arch'] == 'hbm_only']
        for r in rs:
            if hbm:
                r['norm_perf_per_watt'] = r['perf_per_watt_GFLOPS_W'] / hbm[0]['perf_per_watt_GFLOPS_W']
                e0 = hbm[0]['_energy']['E_offchip']
                for k in ('E_migration', 'E_offchip_onchip', 'E_offchip_static', 'E_offchip'):
                    r['_energy']['norm_' + k] = r['_energy'][k] / e0
            ideal = [x for x in rs if x['arch'] == 'ideal' and x['tier1_ratio'] == r['tier1_ratio']]
            if ideal and ideal[0]['migration_GB'] > 0:
                r['norm_migration_ideal'] = r['migration_GB'] / ideal[0]['migration_GB']
    return rows


def write_csv(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k in cols})


def write_all(out_dir, rows, extras=None, tag=''):
    write_csv(os.path.join(out_dir, f'summary{tag}.csv'), rows, SUMMARY_COLS)
    erows = [dict(arch=r['arch'], tier1_ratio=r['tier1_ratio'], **r['_energy']) for r in rows]
    write_csv(os.path.join(out_dir, f'energy_breakdown{tag}.csv'), erows, ENERGY_COLS)
    if extras:
        for name, (cols, data) in extras.items():
            write_csv(os.path.join(out_dir, name), data, cols)


def timeline_rows(eng):
    g = eng.g
    out = []
    for r in eng.records:
        op = g.ops[r.oid]
        out.append(dict(oid=r.oid, name=op.name, phase=op.phase, T1_us=r.T1 * 1e6, T2_us=r.T2 * 1e6,
                        T3_us=r.T3 * 1e6, compute_us=r.compute * 1e6, stall_us=r.stall * 1e6,
                        offchip_rd_MB=r.offchip_rd / 1e6, offchip_wr_MB=r.offchip_wr / 1e6))
    return out


TIMELINE_COLS = ['oid', 'name', 'phase', 'T1_us', 'T2_us', 'T3_us', 'compute_us', 'stall_us', 'offchip_rd_MB',
                 'offchip_wr_MB']
