"""DeepTM [56] as modeled in Sec. 5.1: the first layer uses the ILP placement of AutoTM. From the second layer
(DRL), output data is written to Tier 1 and the evictions this needs cost no runtime (no OOM / page-fault
handling overhead); the moved data still counts as migration traffic and energy."""
from .autotm import AutoTM


class DeepTM(AutoTM):
    name = 'deeptm'

    def attach(self, ts):
        super().attach(ts)
        self.first_units = set()
        seen = set()
        for op in self.g.ops:
            if op.ltype not in seen:
                seen.add(op.ltype)
                self.first_units.add(op.unit)
        self.drl = False

    def unit_start(self, unit, now):
        self.drl = unit not in self.first_units
        self.ts.free_evict = False
        super().unit_start(unit, now)

    def before_op(self, i, now):
        self.ts.free_evict = False                 # promotions (and the evictions they need) take time
        super().before_op(i, now)

    def output_t1(self, tid, oid, now):
        if not self.drl:
            return super().output_t1(tid, oid, now)
        # DRL phase: Tier 1 writes proceed without OOM overhead; the eviction an OOM needs costs no runtime
        self.ts.free_evict = True
        return float(self.g.tensors[tid].nbytes) if self.g.next_use(tid, oid) is not None else 0.0
