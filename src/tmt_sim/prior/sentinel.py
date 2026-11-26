"""Sentinel [43] as modeled in Sec. 5.1 (simplified): the accelerator prefetches only from Tier 1. Data needed
by the next operations is promoted proactively, data already used is demoted at every migration interval.
It behaves like the vertically-tiered systems of Section 2 (every request goes through Tier 1)."""
from ..core.policy_base import Policy


class Sentinel(Policy):
    name = 'sentinel'
    replacement = 'lru'
    whole_tensor = True
    writeback_on_free = True    # data already used is demoted (Sec. 5.1), like the vertically-tiered systems

    def attach(self, ts):
        super().attach(ts)
        self.done = -1
        self.interval = max(1, self.c.sentinel_interval)

    def output_t1(self, tid, oid, now):
        return float(self.g.tensors[tid].nbytes)

    def before_op(self, i, now):
        last = min(len(self.g.ops) - 1, i + self.c.lookahead)
        for j in range(max(i, self.done + 1), last + 1):
            prot = self.protect(i)
            for tid, _ in self.g.ops[j].inputs:
                if self.ts.alive[tid] and self.ts.uncached(tid) > 0:
                    self.ts.promote(tid, self.ts.uncached(tid), now, exclude=prot)
        self.done = max(self.done, last)

    def read(self, tid, nfetch, now, oid):
        ts, ch, st = self.ts, self.e.ch, self.e.stats
        ready = max(now, ts.ready[tid])
        if ts.uncached(tid) > 0:
            ready = max(ready, ts.promote(tid, ts.uncached(tid), now, exclude=self.protect(oid)))
        rest = ts.uncached(tid)
        if rest <= 0:
            return ts.read_tier1(tid, nfetch, ready)
        end = ready                                 # does not fit in Tier 1: streamed through it every pass
        vol = rest * nfetch
        e1 = max(ch.t2r.transfer(ready, vol), ch.hbm.transfer(ready, vol))
        end = max(end, ch.hbm.transfer(e1, vol))
        for k in ('mig_t2_rd', 'mig_t1_wr', 'promoted', 't1_rd'):
            setattr(st, k, getattr(st, k) + rest * nfetch)
        return end

    def after_op(self, oid, now):
        """Migration interval: demote the Tier 1 data that the next interval does not use."""
        if (oid + 1) % self.interval:
            return
        ts = self.ts
        horizon = oid + self.interval + self.c.lookahead
        keep = self.protect(oid + 1)
        for tid in list(ts.res1):
            if tid in keep or tid in ts.pinned:
                continue
            nu = self.g.next_use(tid, oid)
            if nu is None or nu > horizon:
                ts.evict(tid, ts.t1[tid], now)
