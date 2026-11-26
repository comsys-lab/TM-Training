"""AutoTM [19] as modeled in Sec. 5.1 (simplified): for every operation the four placement cases (input data
in Tier 1 or Tier 2) x (output data in Tier 1 or Tier 2) are compared and the fastest one is applied. Cases
that are equally fast keep the data in Tier 1 (AutoTM fills the fast memory first); `autotm_tie: tier2` leaves
them in Tier 2 instead. Tensors are moved as a whole right before the operation (synchronous move nodes),
Tier 1 is replaced with LRU."""
from ..baseline.oracle import budget, candidate_inputs
from ..core.policy_base import Policy


class AutoTM(Policy):
    name = 'autotm'
    replacement = 'lru'
    whole_tensor = True

    def attach(self, ts):
        super().attach(ts)
        self.done = -1

    def before_op(self, i, now):
        if i <= self.done:
            return
        self.done = i
        ts = self.ts
        cands = candidate_inputs(self, i)
        direct = sum(ts.uncached(t) * nf for t, nf in cands) / self.c.bw2_read
        if self.c.autotm_tie == 'tier2' and direct <= budget(self.e.ref, i):
            return                                  # inputs in Tier 2: as fast as Tier 1
        prot = self.protect(i)
        for t, nf in sorted(cands, key=lambda x: -ts.uncached(x[0]) * x[1]):
            if ts.uncached(t) > 0:
                ts.promote(t, ts.uncached(t), now, exclude=prot)

    def output_t1(self, tid, oid, now):
        j = self.g.next_use(tid, oid)
        if j is None:
            return 0.0
        size = self.g.tensors[tid].nbytes
        nf = self.e.nfetch(self.g.ops[j], tid, self.g.role_in(j, tid))
        slow = size * nf / self.c.bw2_read > budget(self.e.ref, j)
        return float(size) if (slow or self.c.autotm_tie != 'tier2') else 0.0
