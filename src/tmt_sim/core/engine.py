"""Op-level event-driven simulation of one chip.

Per op i (program order):
  T1  earliest time its operands can be prefetched into CMEM (enough CMEM space and a free CMEM buffer;
      `cmem_buffers` ops in flight = double buffering, Sec. 3.2 P=0)
  T2  CMEM -> VMEM / start of the GEMM (core free and the first tile arrived, P=1)
  T3  end of the GEMM (all tiles arrived and computed, P=2)
Operands are read from the tiers through the bandwidth channels; outputs are kept in CMEM when only the next
op reuses them (Sec. 4.3), otherwise written to the tiers chosen by the policy.
"""
import math
import re
from collections import deque

from .channels import Channels
from .tiers import Stats, TierState


class OpRecord:
    __slots__ = ('oid', 'T1', 'T2', 'T3', 'compute', 'stall', 'core_free', 'offchip_rd', 'offchip_wr', 'kept',
                 'stream')

    def __init__(self, oid):
        self.oid = oid


class Engine:
    def __init__(self, cfg, graph, cost, policy_cls, reference=None, onchip_scale=1.0, boost=None):
        self.c = cfg
        self.boost = boost
        self.onchip_scale = onchip_scale         # on-chip energy calibration factor (used by the DPM)
        self.g = graph
        self.cost = cost
        self.ref = reference                     # HBM-only records (oracle policies)
        self.stats = Stats()
        self.ch = Channels(cfg)
        self.policy = policy_cls(self)
        cap1, cap2 = self.policy.capacities()
        self.ts = TierState(self, cap1, cap2, self.policy.vertical)
        self.policy.attach(self.ts)
        self.records = []
        self.unit_marks = []                     # (unit, start time, end time, stats snapshot at end)
        self.onchip = dict(vmem_bytes=0.0, cmem_bytes=0.0, macs=0.0)
        self.kept_now = set()
        self.now = 0.0
        self._share = self._shared_passes()

    def _shared_passes(self):
        """Off-chip passes of data shared by the sibling GEMMs of one attention head.

        Get Q / Get K / Get V of a head run back to back on the same layer input, and each of their weight
        matrices fills only N of the ColMXUs weight columns. Their weights are loaded side by side, so the
        shared input is streamed from off-chip once per MXU weight load,
            passes = ceil(sum of the sibling weight columns / ColMXUs)        (Alg. 2, NMXUFetch)
        instead of once per projection (Sec. 4.2: self-attention data is accessed off-chip once per data).
        Heads are processed one after another (Table 4 / Sec. 3.1), so nothing is shared across heads.
        The same holds for the gradient that the backward GEMMs of a head accumulate (dX): it is accumulated
        on chip and written back once per weight load. `attention_input_sharing: none` disables this.
        Returns {(op id, tensor id, kind): passes charged to this op}."""
        g, c = self.g, self.c
        groups = {}
        if c.attn_sharing == 'none':
            return {}
        def head(op):
            m = re.search(r'_h(\d+)', op.name)
            if c.attn_sharing == 'layer':
                return 'all'
            return m.group(1) if m else None
        for op in g.ops:
            if not op.is_gemm:
                continue
            ins = {t for t, r in op.inputs if r == 'in'}
            accs = {t for t, r in op.inputs if r == 'acc'}
            for t in ins:
                if op.N < c.col_mxus and len(ins) == 1:
                    groups.setdefault((t, op.unit, op.phase, head(op), 'in'), []).append((op.oid, op.N))
            for t in op.outputs:
                # accumulated gradients: the op's own weight-side dimension is K (dA = dY . B^T)
                if op.otype.startswith('igd_') and op.K < c.col_mxus and len(g.tensors[t].uses) > 0 \
                        and (t in accs or self._accumulated(t)):
                    groups.setdefault((t, op.unit, op.phase, head(op), 'acc'), []).append((op.oid, op.K))
        share = {}
        for (t, _, _, hd, kind), members in groups.items():
            if len(members) < 2 or hd is None:
                continue
            passes = math.ceil(sum(n for _, n in members) / c.col_mxus)
            for oid, _ in members:
                share[(oid, t, kind)] = passes / len(members)
        return share

    def _accumulated(self, tid):
        """True when several ops write tid (in-place accumulation)."""
        if not hasattr(self, '_writers'):
            w = {}
            for op in self.g.ops:
                for t in op.outputs:
                    w[t] = w.get(t, 0) + 1
            self._writers = w
        return self._writers.get(tid, 0) > 1

    # ------------------------------------------------------------------ helpers
    def nfetch(self, op, tid, role):
        """Off-chip passes over an operand (Alg. 2 OffChipAccessPerData)."""
        if not op.is_gemm or role in ('w', 'x'):
            return 1
        if role == 'acc':
            return self._share.get((op.oid, tid, 'acc'), 1)
        d_core = self.g.tensors[tid].nbytes / self.c.cores
        if d_core < self.c.sram_per_core:
            return 1
        sh = self._share.get((op.oid, tid, 'in'))
        if sh is not None:
            return sh
        return max(1, math.ceil(op.N / self.c.col_mxus))

    def keep_in_cmem(self, tid, oid):
        """Output stays on chip when the very next op consumes it and it fits (Sec. 4.3)."""
        nu = self.g.next_use(tid, oid)
        return nu == oid + 1 and self.g.tensors[tid].nbytes <= self.c.cmem * self.c.cmem_op_share

    # ------------------------------------------------------------------ main loop
    def run(self):
        g, c, ts, pol = self.g, self.c, self.ts, self.policy
        cmem_cap = c.cmem
        share = c.cmem * c.cmem_op_share
        inflight = deque()                       # (T3, reserved bytes)
        reserved = 0.0
        core_free = 0.0
        t1_prev = 0.0
        kept = set()
        pending_free = []
        cur_unit = -1
        unit_start = 0.0
        for op in g.ops:
            i = op.oid
            if op.unit != cur_unit:
                if cur_unit >= 0:
                    self.unit_marks.append((cur_unit, unit_start, core_free, self.stats.snapshot(), dict(self.onchip),
                                        self.channel_snapshot()))
                cur_unit = op.unit
                unit_start = core_free
                pol.unit_start(cur_unit, core_free)
            ts.cursor = i
            in_tids = []
            seen = set()
            for tid, role in op.inputs:
                if tid not in seen:
                    seen.add(tid)
                    in_tids.append((tid, role))
            fetch_bytes = sum(g.tensors[t].nbytes * self.nfetch(op, t, r) for t, r in in_tids if t not in kept)
            out_bytes = sum(g.tensors[t].nbytes for t in op.outputs)
            res = min(share, fetch_bytes + out_bytes)
            # T1: CMEM space for this op (ops in flight release their space at T3)
            t1 = t1_prev
            while inflight and (cmem_cap - reserved < res or len(inflight) >= c.cmem_buffers):
                t3j, rj = inflight.popleft()
                reserved -= rj
                t1 = max(t1, t3j)
            while inflight and inflight[0][0] <= t1:
                reserved -= inflight.popleft()[1]
            self.now = t1
            pol.before_op(i, t1)
            # operand fetch
            fetch_end = t1
            rd = 0.0
            for tid, role in in_tids:
                if tid in kept:
                    self.onchip['cmem_bytes'] += g.tensors[tid].nbytes
                    pol.on_access(tid, i, t1)
                    continue
                nf = self.nfetch(op, tid, role)
                end = pol.read(tid, nf, t1, i)
                rd += g.tensors[tid].nbytes * nf
                fetch_end = max(fetch_end, end)
                pol.on_access(tid, i, t1)
            comp = self.cost.op_cycles(op) / c.clock_hz
            if op.is_gemm:
                frac = min(1.0, res / fetch_bytes) if fetch_bytes > 0 else 1.0
                first = t1 + (fetch_end - t1) * frac
                T2 = max(core_free, first)
                T3 = max(T2 + comp, fetch_end)
            else:
                T2 = max(core_free, fetch_end)
                T3 = T2
            rec = OpRecord(i)
            rec.T1, rec.T2, rec.T3, rec.compute = t1, T2, T3, comp
            rec.core_free = core_free
            rec.stream = fetch_bytes + out_bytes > share
            rec.stall = max(0.0, T3 - core_free - comp)
            self.now = T3
            rec.offchip_rd = rd
            self.kept_now = kept
            pol.on_timing(i, t1, T2, T3)
            # outputs
            new_kept = set()
            wr = 0.0
            for tid in op.outputs:
                if ts.alive[tid]:                         # in-place accumulation: rewrite
                    ts.free(tid, rewrite=True)
                nu = g.next_use(tid, i)
                k = self.keep_in_cmem(tid, i)
                if k:
                    new_kept.add(tid)
                    self.stats.kept_cmem += g.tensors[tid].nbytes
                    self.onchip['cmem_bytes'] += g.tensors[tid].nbytes
                later = g.next_use(tid, i + 1) if k else nu
                if nu is None:
                    pol.write_result(tid, i, T3)          # unit result (Z, dX, dW): written, then dead
                    wr += g.tensors[tid].nbytes
                elif k and later is None:
                    ts.alive[tid] = True                  # lives only on chip
                    ts.ready[tid] = T3
                else:
                    # placement is decided for the first op that reads it from off-chip (not the CMEM consumer)
                    ref_op = i + 1 if k else i
                    want1 = pol.output_t1(tid, ref_op, T3)
                    wf = self._share.get((i, tid, 'acc'), 1.0)   # accumulated on chip: partial write-back
                    ts.place(tid, want1, T3, write=True, exclude=pol.protect(i),
                             admit_key=pol.admit_key(tid, ref_op), wfrac=wf)
                    wr += g.tensors[tid].nbytes * wf
                    pol.on_access(tid, i, T3)
            rec.offchip_wr = wr
            rec.kept = len(new_kept)
            self.records.append(rec)
            # on-chip counters (both cores)
            if op.is_gemm:
                gc = self.cost.gemm(op.M, op.K, op.N)
                words = (gc.ifmap_sram + gc.filter_sram + gc.ofmap_sram) * op.repeat * c.cores
                self.onchip['vmem_bytes'] += words * c.dtype
                self.onchip['macs'] += gc.macs * op.repeat * c.cores
            self.onchip['cmem_bytes'] += 2 * (rd + wr)    # CMEM write + read of every off-chip transfer
            # dead inputs release their memory (now, or at the end of the phase / unit)
            for tid, _ in in_tids:
                if g.next_use(tid, i) is None and tid not in op.outputs:
                    if c.free_dead == 'op':
                        ts.free(tid)
                    else:
                        pending_free.append(tid)
            nxt = g.ops[i + 1] if i + 1 < len(g.ops) else None
            if pending_free and (nxt is None or nxt.unit != op.unit or
                                 (c.free_dead == 'phase' and nxt.phase != op.phase)):
                for tid in pending_free:
                    ts.free(tid)
                pending_free = []
            kept = new_kept
            for tid in list(kept):
                if not ts.alive[tid]:
                    kept.discard(tid)
            inflight.append((T3, res))
            reserved += res
            core_free = T3
            t1_prev = t1
            pol.after_op(i, T3)
            self.ch.prune(t1)
        self.unit_marks.append((cur_unit, unit_start, core_free, self.stats.snapshot(), dict(self.onchip),
                                        self.channel_snapshot()))
        return self

    def channel_snapshot(self):
        return {ch.name: (ch.busy, ch.bg_busy) for ch in self.ch.all}
