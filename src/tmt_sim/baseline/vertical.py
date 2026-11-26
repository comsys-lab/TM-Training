"""Vertically-tiered memory systems of Section 2: Tier 2 (32 GB) holds all data, Tier 1 is a page cache
(Unison-Cache-like, simplified to a fully-associative page cache). Every request goes through Tier 1."""
from ..core.policy_base import Policy


class _Vertical(Policy):
    vertical = True
    whole_tensor = True
    writeback_on_free = True    # hardware cache: dirty data is written back to its Tier 2 home

    def capacities(self):
        return self.c.tier1_capacity, self.c.total_capacity

    def output_t1(self, tid, oid, now):
        return self.g.tensors[tid].nbytes          # write-allocate (dirty)

    def read(self, tid, nfetch, now, oid):
        ts, ch, st = self.ts, self.e.ch, self.e.stats
        ready = max(now, ts.ready[tid])
        if ts.uncached(tid) > 0:                   # page fault: fill from Tier 2 first
            ready = max(ready, ts.promote(tid, ts.uncached(tid), now, exclude=self.protect(oid),
                                          admit_key=self.admit_key(tid, oid - 1)))
        cached = ts.t1[tid]
        end = ready
        if cached > 0:
            end = ch.hbm.transfer(max(ready, ts.t1_ready[tid]), cached * nfetch)
            st.t1_rd += cached * nfetch
        rest = ts.uncached(tid)
        if rest > 0:                               # does not fit: streamed through Tier 1 every pass
            vol = rest * nfetch
            e1 = max(ch.t2r.transfer(ready, vol), ch.hbm.transfer(ready, vol))
            end = max(end, ch.hbm.transfer(e1, vol))
            st.mig_t2_rd += rest * nfetch
            st.mig_t1_wr += rest * nfetch
            st.promoted += rest * nfetch
            st.t1_rd += rest * nfetch
        return end


class VerOff(_Vertical):
    """Belady replacement + proactive fill of the operands of the next ops."""
    name = 'ver_off'
    replacement = 'belady'
    belady_admission = True

    def attach(self, ts):
        super().attach(ts)
        self.done = -1

    def before_op(self, i, now):
        last = min(len(self.g.ops) - 1, i + self.c.lookahead)
        for j in range(max(i, self.done + 1), last + 1):
            prot = self.protect(i)
            for tid, _ in self.g.ops[j].inputs:
                if self.ts.alive[tid] and self.ts.uncached(tid) > 0:
                    self.ts.promote(tid, self.ts.uncached(tid), now, exclude=prot, admit_key=-j)
        self.done = max(self.done, last)


class VerOn(_Vertical):
    """Demand fill on a Tier 1 miss, LRU replacement."""
    name = 'ver_on'
    replacement = 'lru'
