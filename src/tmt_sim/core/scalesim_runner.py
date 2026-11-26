"""Compute cost of every GEMM (per core) with SCALE-Sim or its analytical WS model.

The SCALE-Sim scale-out model (`src/scalesim/Scale_out_sim.py`) splits the filter columns (N) over the pod grid
columns and the ifmap rows (M) over the grid rows. Per pod it uses
    cycles = (2*R + C + m - 1) * ceil(k / R) * ceil(n / C)
The analytical backend implements exactly that formula plus WS SRAM access counts. The `scalesim` backend runs
SCALE-Sim in-process (only practical for small operand matrices) and is used by `validate-scalesim`.
"""
import csv
import math
import os
import sys

from .config import SCALESIM_SRC, TOPOLOGY_DIR


class GemmCost:
    __slots__ = ('cycles', 'ifmap_sram', 'filter_sram', 'ofmap_sram', 'macs', 'util', 'backend')

    def __init__(self, cycles, ifmap_sram, filter_sram, ofmap_sram, macs, util, backend):
        self.cycles, self.ifmap_sram, self.filter_sram, self.ofmap_sram = cycles, ifmap_sram, filter_sram, ofmap_sram
        self.macs, self.util, self.backend = macs, util, backend


def analytical_cost(M, K, N, R, C, grid):
    """Per-core cost of one GEMM (M x K) . (K x N) on a grid of R x C weight-stationary arrays."""
    gr, gc = grid
    m_pod = math.ceil(M / gr)
    n_pod = math.ceil(N / gc)
    used_r = math.ceil(M / m_pod)
    used_c = math.ceil(N / n_pod)
    cycles = (2 * R + C + m_pod - 1) * math.ceil(K / R) * math.ceil(n_pod / C)
    pods = used_r * used_c
    # SRAM access counts (words), summed over the used pods
    ifmap = m_pod * K * math.ceil(n_pod / C) * pods
    filt = K * n_pod * pods
    ofmap = m_pod * n_pod * math.ceil(K / R) * pods
    macs = M * K * N
    util = macs / (cycles * R * C * gr * gc)
    return GemmCost(cycles, ifmap, filt, ofmap, macs, util, 'analytical')


def _import_scalesim():
    if SCALESIM_SRC not in sys.path:
        sys.path.insert(0, SCALESIM_SRC)
    import Scale_out_sim  # noqa: E402
    return Scale_out_sim


def write_topology(path, shapes):
    """shapes: list of (name, M, K, N). SCALE-Sim GEMM topology (IFMAP H = M, Channels = K, Num Filter = N)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write('Layer name, IFMAP Height, IFMAP Width, Filter Height, Filter Width, Channels, Num Filter, Strides,\n')
        for name, M, K, N in shapes:
            f.write(f'{name},{M},1,1,1,{K},{N},1,\n')


def scalesim_costs(cfg_file, topo_file, grid, cycle_accurate=True, quiet=True):
    """Run SCALE-Sim scale-out on a topology file. Returns per-layer dicts:
    cycles (Scale_out formula), cycles_ca (single-pod cycle-accurate demand-matrix length) and SRAM counts."""
    sos = _import_scalesim()
    import contextlib
    import io
    sim = sos.scaled_out_simulator()
    sim.set_params(topology_filename=topo_file, single_arr_config_file=cfg_file,
                   grid_rows=grid[0], grid_cols=grid[1], dataflow='ws', mnk_input=False, batch_size=1)
    buf = io.StringIO()
    with (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()):
        sim.run_simulations_all_layers()
        sim.calc_overall_stats_all_layer()
    res = []
    nl = sim.topo_obj.get_num_layers()
    for lid in range(nl):
        row = dict(cycles=float(max(sim.stats_compute_cycles[lid])),
                   ifmap_sram=float(sum(x for x in sim.stats_ifmap_sram_reads[lid] if x >= 0)),
                   filter_sram=float(sum(x for x in sim.stats_filter_sram_reads[lid] if x >= 0)),
                   ofmap_sram=float(sum(x for x in sim.stats_ofmap_sram_writes[lid] if x >= 0)))
        if cycle_accurate:
            row['cycles_ca'] = _cycle_accurate_pod(sos, sim, lid)
        res.append(row)
    return res


def _cycle_accurate_pod(sos, sim, lid):
    """Cycle-accurate compute cycles of pod 0 from SCALE-Sim's WS demand matrices (no memory stalls)."""
    from scalesim.compute.operand_matrix import operand_matrix as opmat
    om = opmat()
    om.set_params(config_obj=sim.single_arr_cfg, topoutil_obj=sim.topo_obj, layer_id=lid, batch_size=1)
    _, ifm = om.get_ifmap_matrix()
    _, fil = om.get_filter_matrix()
    _, ofm = om.get_ofmap_matrix()
    i_p, f_p, o_p = sim.get_opmat_parts(ifm, fil, ofm, 0, 0)
    cs = sos.systolic_compute_ws()
    cs.set_params(config_obj=sim.single_arr_cfg, ifmap_op_mat=i_p, filter_op_mat=f_p, ofmap_op_mat=o_p)
    dm, _, _ = cs.get_demand_matrices()
    return float(dm.shape[0])


class CostModel:
    """Caches per-core GEMM costs by shape for one experiment and writes topology / op_costs files."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = {}

    def gemm(self, M, K, N):
        key = (M, K, N)
        if key not in self.cache:
            c = self.cfg
            self.cache[key] = analytical_cost(M, K, N, c.array_rows, c.array_cols, c.pod_grid)
        return self.cache[key]

    def op_cycles(self, op):
        if not op.is_gemm:
            return 0.0
        return self.gemm(op.M, op.K, op.N).cycles * op.repeat

    def prepare(self, graph):
        """Fill the cache for all ops; with backend `scalesim`, small shapes are simulated by SCALE-Sim."""
        shapes = {}
        for op in graph.ops:
            if op.is_gemm:
                shapes.setdefault((op.M, op.K, op.N), op.otype)
        for (M, K, N) in shapes:
            self.gemm(M, K, N)
        c = self.cfg
        topo = os.path.join(TOPOLOGY_DIR, c.name, f'{c.name}_unique_gemms.csv')
        named = [(f'{t}_{M}x{K}x{N}', M, K, N) for (M, K, N), t in shapes.items()]
        write_topology(topo, named)
        if c.backend == 'scalesim':
            small = [s for s in named if s[1] * s[2] + s[2] * s[3] <= 2_000_000]
            if small:
                tf = os.path.join(c.out_dir('scalesim_results'), 'small_gemms.csv')
                write_topology(tf, small)
                for (name, M, K, N), r in zip(small, scalesim_costs(c.scalesim_cfg, tf, c.pod_grid, cycle_accurate=False)):
                    a = self.cache[(M, K, N)]
                    self.cache[(M, K, N)] = GemmCost(r['cycles'], r['ifmap_sram'], r['filter_sram'], r['ofmap_sram'],
                                                     a.macs, a.util, 'scalesim')
        self.write(graph)
        return topo

    def write(self, graph):
        path = os.path.join(self.cfg.out_dir('scalesim_results'), 'op_costs.csv')
        seen = {}
        for op in graph.ops:
            if op.is_gemm and (op.otype, op.M, op.K, op.N) not in seen:
                seen[(op.otype, op.M, op.K, op.N)] = op
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['otype', 'M', 'K', 'N', 'repeat', 'cycles_per_gemm', 'ifmap_sram', 'filter_sram', 'ofmap_sram',
                        'macs', 'util', 'backend'])
            for (t, M, K, N), op in seen.items():
                g = self.gemm(M, K, N)
                w.writerow([t, M, K, N, op.repeat, g.cycles, g.ifmap_sram, g.filter_sram, g.ofmap_sram, g.macs,
                            round(g.util, 4), g.backend])
        return path
