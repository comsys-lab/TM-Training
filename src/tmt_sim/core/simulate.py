"""Driver: build graph + costs once, run the HBM-only reference, then every architecture."""
import time

from ..baseline.hbm_only import HBMOnly
from ..baseline.horizontal import HorOff, HorOn
from ..baseline.vertical import VerOff, VerOn
from ..prior.autotm import AutoTM
from ..prior.deeptm import DeepTM
from ..prior.sentinel import Sentinel
from ..tmtraining.ideal_policy import Ideal
from ..tmtraining.tmt_policy import TMTraining, TMTrainingOff
from . import energy as E
from .engine import Engine
from .model_graph import Graph
from .report import result_row
from .scalesim_runner import CostModel

ARCHS = {
    'hbm_only': HBMOnly, 'hor_off': HorOff, 'hor_on': HorOn, 'ver_off': VerOff, 'ver_on': VerOn,
    'sentinel': Sentinel, 'autotm': AutoTM, 'deeptm': DeepTM,
    'tm_training': TMTraining, 'tm_training_off': TMTrainingOff, 'ideal': Ideal,
}


class Prepared:
    """Graph and compute costs of one configuration (independent of the tier configuration)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.graph = Graph(cfg)
        self.cost = CostModel(cfg)
        self.topology = self.cost.prepare(self.graph)
        rows, self.data_bytes, self.flops = self.graph.summary()
        self.size_rows = rows


def refine_oracle(cfg, g, cost, cls, ref, scale):
    """Offline refinement of the oracle policies (Hor_Off, Ideal): ops that stall more than in the HBM-only
    run get more data in Tier 1 in the next run. Keeps the run with the best energy efficiency."""
    boost = {}
    best = None
    for _ in range(max(1, cfg.oracle_iters)):
        eng = Engine(cfg, g, cost, cls, reference=ref.records, onchip_scale=scale, boost=dict(boost)).run()
        tot = E.aggregate_iteration(eng, g)
        en = E.energy(cfg, eng.policy, tot, scale)
        eff = tot['flops'] / en['E_total']
        if best is None or eff > best[0]:
            best = (eff, eng, tot, en)
        changed = False
        for r, r0 in zip(eng.records, ref.records):
            excess = r.stall - r0.stall
            if excess > 2e-6:
                rd = max(r.offchip_rd, 1.0)
                inc = min(1.0, excess * cfg.bw2_read / rd + 0.05)
                boost[r.oid] = min(1.0, boost.get(r.oid, 0.0) + inc)
                changed = True
        if not changed:
            break
    return best[1], best[2], best[3]


def simulate(cfg, archs, prepared=None, verbose=True, keep_engines=False):
    """Returns (result rows, engines dict). The graph is rebuilt only when the workload changes."""
    p = prepared if prepared is not None and prepared.cfg.chip_batch == cfg.chip_batch else Prepared(cfg)
    p.cfg = cfg
    g, cost = p.graph, p.cost
    g.cfg = cfg
    rows, engines = [], {}
    t0 = time.time()
    ref = Engine(cfg, g, cost, HBMOnly).run()
    tot = E.aggregate_iteration(ref, g)
    en_ref = E.energy(cfg, ref.policy, tot, 1.0)
    scale = E.calibration_scale(cfg, en_ref)
    for a in archs:
        t = time.time()
        if a == 'hbm_only':
            eng = ref
            tot = E.aggregate_iteration(eng, g)
            en = E.energy(cfg, eng.policy, tot, scale)
        elif ARCHS[a].needs_reference:
            eng, tot, en = refine_oracle(cfg, g, cost, ARCHS[a], ref, scale)
        else:
            eng = Engine(cfg, g, cost, ARCHS[a], reference=ref.records, onchip_scale=scale).run()
            tot = E.aggregate_iteration(eng, g)
            en = E.energy(cfg, eng.policy, tot, scale)
        row = result_row(cfg, a, tot, en, p.data_bytes)
        row['_onchip_scale'] = scale
        rows.append(row)
        if keep_engines:
            engines[a] = eng
        if verbose:
            print(f'  {a:16s} tier1={cfg.tier1_ratio:<6g} time={row["time_s"]:.3f}s  TFLOPS={row["tflops"]:6.1f}  '
                  f'mig={row["migration_GB"]:9.1f}GB  E={row["E_total_J"]:9.1f}J  ({time.time() - t:.1f}s)')
    if verbose:
        print(f'  total {time.time() - t0:.1f}s')
    return rows, engines, p
