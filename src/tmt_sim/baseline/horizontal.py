"""Horizontally-tiered memory systems of Section 2 (both tiers have their own address space)."""
from ..core.policy_base import Policy
from .oracle import budget, candidate_inputs


class HorOff(Policy):
    """Offline optimal: promote data to Tier 1 only when prefetching it directly from Tier 2 would stall the
    op (oracle budget from the HBM-only timeline); Belady replacement; proactive promotion for the next ops."""
    name = 'hor_off'
    whole_tensor = True
    replacement = 'belady'
    belady_admission = True
    needs_reference = True

    def attach(self, ts):
        super().attach(ts)
        self.done = -1

    def before_op(self, i, now):
        last = min(len(self.g.ops) - 1, i + self.c.lookahead)
        for j in range(max(i, self.done + 1), last + 1):
            self.prepare(j, i, now)
        self.done = max(self.done, last)

    def prepare(self, j, i, now):
        ts = self.ts
        cands = candidate_inputs(self, j)
        bw2 = self.c.bw2_read
        bud = budget(self.e.ref, j)
        prot = self.protect(i) | {t for t, _ in cands}
        forced = j in self.boost                  # offline refinement: this op stalled -> all of it in Tier 1
        for t, nf in cands:                       # frequently reused hot data -> Tier 1
            if (forced or self.is_hot(t)) and ts.uncached(t) > 0:
                ts.promote(t, ts.uncached(t), now, exclude=prot, admit_key=-j)
        t2_time = sum(ts.uncached(t) * nf for t, nf in cands) / bw2
        if t2_time <= bud:
            return
        for t, nf in sorted(cands, key=lambda x: -ts.uncached(x[0]) * x[1]):
            if t2_time <= bud:
                break
            unc = ts.uncached(t)
            if unc <= 0:
                continue
            ts.promote(t, unc, now, exclude=prot, admit_key=-j)
            t2_time -= (unc - ts.uncached(t)) * nf / bw2

    def output_t1(self, tid, oid, now):
        j = self.g.next_use(tid, oid)
        if j is None:
            return 0.0
        if self.is_hot(tid) or j in self.boost:
            return float(self.g.tensors[tid].nbytes)
        op = self.g.ops[j]
        nf = self.e.nfetch(op, tid, self.g.role_in(j, tid))
        others = sum(self.ts.uncached(t) * n for t, n in candidate_inputs(self, j) if t != tid)
        size = self.g.tensors[tid].nbytes
        stall = (others + size * nf) / self.c.bw2_read > budget(self.e.ref, j)
        if stall:   # must be in Tier 1: make room even if that evicts data needed sooner
            self.ts.make_space(size, now, self.protect(oid))
        # otherwise Tier 1 only if it fits without evicting data needed sooner (Belady admission, engine)
        return float(size)


class HorOn(Policy):
    """Online: every accessed Tier 2 datum is promoted to Tier 1 on access (read-through: the Tier 2 read
    feeds CMEM and Tier 1 at the same time), outputs go to Tier 1, LRU replacement."""
    name = 'hor_on'
    whole_tensor = True
    replacement = 'lru'

    def output_t1(self, tid, oid, now):
        return self.g.tensors[tid].nbytes

    def read(self, tid, nfetch, now, oid):
        ts, ch, st = self.ts, self.e.ch, self.e.stats
        unc = ts.uncached(tid)
        if unc <= 0:
            return ts.read_direct(tid, nfetch, now)
        ready = max(now, ts.ready[tid])
        end = ready
        a = ts.t1[tid]
        if a > 0:
            end = max(end, ch.hbm.transfer(max(ready, ts.t1_ready[tid]), a * nfetch))
            st.t1_rd += a * nfetch
        # one pass from Tier 2 straight into CMEM, installed into Tier 1 on the way
        end_r = ch.t2r.transfer(ready, unc)
        st.t2_rd += unc
        end = max(end, end_r)
        ts.make_space(unc, now, self.protect(oid))
        amt = min(unc, max(0.0, ts.free1()))
        amt = amt if amt >= unc else (0.0 if ts.whole else float(int(amt // self.c.page) * self.c.page))
        if amt > 0:
            end_w = ch.hbm.transfer(ready, amt)
            st.mig_t1_wr += amt
            st.promoted += amt
            ts._add1(tid, amt)
            ts._sub2(tid, amt)
            ts.t1_ready[tid] = max(ts.t1_ready[tid], end_w)
        if nfetch > 1:      # remaining passes: installed part from Tier 1, the rest again from Tier 2
            rest = (nfetch - 1)
            end = max(end, ch.hbm.transfer(end_r, amt * rest))
            st.t1_rd += amt * rest
            if unc - amt > 0:
                end = max(end, ch.t2r.transfer(end_r, (unc - amt) * rest))
                st.t2_rd += (unc - amt) * rest
        return end
