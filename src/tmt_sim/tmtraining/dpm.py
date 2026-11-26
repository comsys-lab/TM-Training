"""Data Placement Manager: Algorithms 1-3 of the paper (Sec. 4.2).

Interpretations of this simulator:
- Alg. 1: r' is clipped to [0, 1].
- Alg. 3 RuntimeOverhead: T_o = max(0, D(1-r)/BW2 - Treq).
- Alg. 3 Efficiency: throughput per watt = work / E_r (the pseudo-code writes E_r / T_r, but the loop keeps the
  ratio with the larger value, so it must be "larger is better"); slowdown adds static energy P_static * T_o.
- Alg. 3 EnergyOverhead `Tier2Memsize x E_off.s`: HBM static energy scaled by the Tier 1 capacity fraction.
- Static power: Table 2 values per `memory.static_ref_capacity_gb` of capacity.
D is the off-chip transfer volume (size x number of off-chip passes N of Alg. 2). Because all operands of an
op share its window and the Tier 2 channel, the policy passes the op's total operand volume (see tmt_policy).
"""
import math


def split_ratio(tc, d, bw1, bw2):
    """Algorithm 1: smallest r that keeps Tier 2 off the critical path."""
    if d <= 0:
        return 0.0
    treq = tc
    tmin = d / (bw1 + bw2)
    if treq >= tmin:
        r = 1.0 - treq * bw2 / d
    else:
        r = bw1 / (bw1 + bw2)
    return min(1.0, max(0.0, r))


def offchip_access_per_data(cfg, d_core, is_weight, col_weight):
    n_mxu = math.ceil(col_weight / cfg.col_mxus) if col_weight else 1
    if is_weight or d_core < cfg.sram_per_core:
        return 1
    return n_mxu


def onchip_access_per_data(cfg, d_core, is_weight, col_weight):
    n_mxu = math.ceil(col_weight / cfg.col_mxus) if col_weight else 1
    if is_weight:
        return 2, 2
    if d_core < cfg.vmem:
        return 2, 1 + n_mxu
    if d_core < cfg.sram_per_core:
        return 1 + n_mxu, 2 * n_mxu
    return 2 * n_mxu, 2 * n_mxu


class BaselineEnergy:
    """Algorithm 2: runtime / energy of the operation in the HBM-only system."""

    def __init__(self, cfg, d, n, tr, is_weight, col_weight, macs, onchip_scale=1.0):
        c = cfg
        self.d, self.n, self.tr = d, n, tr
        self.p_hbm_static = c.p1_static_w_per_byte * c.total_capacity
        self.e_off_d = d * n * 8 * c.e1_pj_bit * 1e-12
        self.e_off_s = self.p_hbm_static * tr
        ncm, nvm = onchip_access_per_data(c, d / c.cores, is_weight, col_weight)
        self.e_on = onchip_scale * (d * (c.e_cmem * ncm + c.e_vmem * nvm) + c.p_sram_static * tr)
        self.e_mac = onchip_scale * macs * c.e_mac
        self.e_off = self.e_off_d + self.e_off_s
        self.total = self.e_off + self.e_on + self.e_mac


def adjust_ratio(cfg, r0, tc, base, work, onchip_scale=1.0, d_op=None):
    """Algorithm 3: lower r in steps of 1/seq while the energy efficiency improves."""
    c = cfg
    step = 1.0 / c.seq
    d_eff = d_op if d_op is not None else base.d * base.n     # volume sharing the op's window
    bw2 = c.bw2_read * c.tm_bw_margin
    t1_frac = c.tier1_capacity / c.total_capacity
    p_static = (c.p1_static_w_per_byte * c.tier1_capacity + c.p2_static_w + onchip_scale * c.p_sram_static)

    def runtime_overhead(r):
        return max(0.0, d_eff * (1 - r) / bw2 - tc)

    def energy_overhead(r):
        er = (2 * r * base.e_off_d + (1 - r) * d_eff * 8 * c.e2_pj_bit * 1e-12
              + t1_frac * base.e_off_s + c.p2_static_w * base.tr)
        return er - base.e_off

    def efficiency(r):
        return work / (base.total + energy_overhead(r) + p_static * runtime_overhead(r))

    r1, r2 = r0, r0 - step
    while r2 >= -1e-12:
        if efficiency(r1) >= efficiency(r2):
            break
        r1, r2 = r2, r2 - step
    return quantize(max(0.0, r1), c.seq)


def quantize(r, seq):
    """Split in units of one sequence row (Fig. 7(b)); round up so the no-stall bound is kept."""
    return min(1.0, math.ceil(r * seq - 1e-9) / seq)
