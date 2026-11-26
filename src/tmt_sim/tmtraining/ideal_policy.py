"""Ideal (Sec. 5.1): Hor_Off (offline Belady + proactive promotion) + data splitting whose ratio is tuned
precisely with the oracle timing: for every op the smallest Tier 1 fraction that keeps the direct Tier 2
prefetch within the op's prefetch budget, in steps of 1 / (split_step_div x seq). The oracle then refines the
ratios offline: ops that still stall (Tier 2 contention the budget cannot see) get a larger Tier 1 share in
the next run (core/simulate.py, up to `oracle_refine_iters` runs, best energy efficiency kept)."""
import math

from ..baseline.horizontal import HorOff
from ..baseline.oracle import budget, candidate_inputs


class Ideal(HorOff):
    name = 'ideal'
    whole_tensor = False        # data splitting

    def op_ratio(self, j, extra=None):
        cands = candidate_inputs(self, j)
        total = sum(self.g.tensors[t].nbytes * nf for t, nf in cands if not self.is_hot(t))
        if extra is not None:
            total += extra
        if total <= 0:
            return 0.0
        allowed = budget(self.e.ref, j) * self.c.bw2_read
        r = min(1.0, max(0.0, 1.0 - allowed / total) + self.boost.get(j, 0.0))
        steps = self.c.ideal_div * self.c.seq
        return min(1.0, math.ceil(r * steps - 1e-9) / steps)

    def prepare(self, j, i, now):
        ts = self.ts
        r = self.op_ratio(j)
        cands = candidate_inputs(self, j)
        prot = self.protect(i) | {t for t, _ in cands}
        for t, nf in cands:
            tt = self.g.tensors[t]
            short = (1.0 if self.is_hot(t) else r) * tt.nbytes - ts.t1[t]
            if short > self.c.page:
                ts.promote(t, short, now, exclude=prot, admit_key=-j)

    def output_t1(self, tid, oid, now):
        j = self.g.next_use(tid, oid)
        if j is None:
            return 0.0
        t = self.g.tensors[tid]
        if self.is_hot(tid):
            return float(t.nbytes)
        nf = self.e.nfetch(self.g.ops[j], tid, self.g.role_in(j, tid))
        r = self.op_ratio(j, extra=t.nbytes * nf)
        if r > 0:   # the no-stall share must be in Tier 1
            self.ts.make_space(r * t.nbytes, now, self.protect(oid))
        # the rest goes to Tier 1 only if it fits without evicting data needed sooner (Belady admission)
        return float(t.nbytes)
