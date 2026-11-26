"""Energy model: action counts x energy per action + static power x time."""

BIT = 8


def unit_deltas(eng):
    """Per unit: duration, stats delta and on-chip counter delta."""
    out = []
    prev_s, prev_o, prev_c = None, None, None
    for (unit, t0, t1, snap, onc, chs) in eng.unit_marks:
        ds = {k: v - (prev_s[k] if prev_s else 0.0) for k, v in snap.items()}
        do = {k: v - (prev_o[k] if prev_o else 0.0) for k, v in onc.items()}
        dur = t1 - t0
        # background traffic drains in idle channel time; a unit is extended when it does not fit
        need = 0.0
        for name, (fg, bg) in chs.items():
            pf, pb = prev_c[name] if prev_c else (0.0, 0.0)
            need = max(need, (fg - pf) + (bg - pb))
        out.append(dict(unit=unit, time=max(dur, need), bg_extension=max(0.0, need - dur), stats=ds, onchip=do))
        prev_s, prev_o, prev_c = snap, onc, chs
    return out


def aggregate_iteration(eng, graph):
    """Iteration = sum over layer types of u1 + (count - 1) * u2 (warm-up + steady state)."""
    deltas = {d['unit']: d for d in unit_deltas(eng)}
    by_type = {}
    for (lt, ui, a, b, count) in graph.unit_bounds:
        by_type.setdefault(lt, []).append((graph.ops[a].unit, count, a, b))
    total = dict(time=0.0, stats={}, onchip={}, flops=0.0, stall=0.0)
    recs = eng.records

    def add(d, w, a, b):
        total['time'] += w * d['time']
        total['stall'] += w * d['bg_extension']
        for k, v in d['stats'].items():
            total['stats'][k] = total['stats'].get(k, 0.0) + w * v
        for k, v in d['onchip'].items():
            total['onchip'][k] = total['onchip'].get(k, 0.0) + w * v
        total['flops'] += w * sum(op.flops for op in graph.ops[a:b + 1])
        total['stall'] += w * sum(r.stall for r in recs[a:b + 1])

    for lt, units in by_type.items():
        count = units[0][1]
        first, steady = units[0], units[-1]
        add(deltas[first[0]], 1.0, first[2], first[3])
        if count > 1:
            add(deltas[steady[0]], float(count - 1), steady[2], steady[3])
    return total


def energy(cfg, policy, total, onchip_scale):
    c = cfg
    s = total['stats']
    T = total['time']
    cap1, cap2 = policy.capacities()
    tiered = cap2 > 0
    e1 = (c.e1_pj_bit if tiered else c.e1_hbm_only_pj_bit) * 1e-12 * BIT
    e2_pj, p2_static = c.tier2_energy(cap2)       # vertical: Tier 2 = 32 GB, horizontal: 32 GB - Tier 1
    e2 = e2_pj * 1e-12 * BIT
    mig = (s['mig_t1_rd'] + s['mig_t1_wr']) * e1 + (s['mig_t2_rd'] + s['mig_t2_wr']) * e2
    dem = (s['t1_rd'] + s['t1_wr']) * e1 + (s['t2_rd'] + s['t2_wr']) * e2
    p_static = c.p1_static_w_per_byte * cap1 + p2_static
    static = p_static * T
    o = total['onchip']
    on_raw = (o['vmem_bytes'] * c.e_vmem + o['cmem_bytes'] * c.e_cmem + o['macs'] * c.e_mac
              + c.p_sram_static * T)
    on = on_raw * onchip_scale
    off = mig + dem + static
    return dict(E_migration=mig, E_offchip_onchip=dem, E_offchip_static=static, E_offchip=off,
                E_onchip=on, E_onchip_raw=on_raw, E_total=off + on,
                E_tier1=(s['t1_rd'] + s['t1_wr'] + s['mig_t1_rd'] + s['mig_t1_wr']) * e1
                + c.p1_static_w_per_byte * cap1 * T,
                E_tier2=(s['t2_rd'] + s['t2_wr'] + s['mig_t2_rd'] + s['mig_t2_wr']) * e2
                + p2_static * T)


def calibration_scale(cfg, e_hbm):
    """Scale of the on-chip energy so that off-chip memory is `calib_share` of the HBM-only total (Sec. 2:
    27.6 %). Returns 1.0 when calibration is disabled."""
    share = cfg.calib_share
    if not share:
        return 1.0
    return (e_hbm['E_offchip'] / share - e_hbm['E_offchip']) / e_hbm['E_onchip_raw']
