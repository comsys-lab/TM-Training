"""Tier 1 / Tier 2 state, data movement and accounting.

Horizontal (exclusive): every live tensor has t1 + t2 = size bytes (Tier 1 part = leading sequence rows).
Vertical: Tier 2 is the home of every tensor (t2 = size); t1 is the cached part (Tier 1 = page cache),
`dirty` is the part of the cached bytes that must be written back on eviction.
"""
import math

INF = float('inf')


class Stats:
    KEYS = ('t1_rd', 't1_wr', 't2_rd', 't2_wr',                  # off-chip <-> on-chip (demand)
            'mig_t1_rd', 'mig_t1_wr', 'mig_t2_rd', 'mig_t2_wr',  # Tier 1 <-> Tier 2 (migration)
            'promoted', 'demoted', 'kept_cmem', 'freed_t1', 't2_overflow')

    def __init__(self):
        for k in self.KEYS:
            setattr(self, k, 0.0)

    def snapshot(self):
        return {k: getattr(self, k) for k in self.KEYS}


class TierState:
    def __init__(self, eng, cap1, cap2, vertical):
        self.e = eng
        self.c = eng.c
        self.g = eng.g
        self.ch = eng.ch
        self.st = eng.stats
        self.vertical = vertical
        # no data splitting: a tensor is stored / promoted / evicted as a whole (Section 2 systems)
        self.whole = bool(getattr(eng.policy, 'whole_tensor', False))
        # lifetime-aware systems drop Tier 1 data that is never read again instead of demoting it
        self.discard_dead = bool(getattr(eng.policy, 'lifetime_aware', False))
        # systems whose Tier 1 is a cache of Tier 2 write data back when it leaves Tier 1, used again or not
        self.writeback_on_free = bool(getattr(eng.policy, 'writeback_on_free', False))
        self.cap1 = float(cap1)
        self.cap2 = float(cap2)
        n = len(self.g.tensors)
        self.t1 = [0.0] * n
        self.t2 = [0.0] * n
        self.dirty = [0.0] * n
        self.t1_ready = [0.0] * n      # Tier 1 part valid (promotion / write done)
        self.ready = [0.0] * n         # data written (any tier)
        self.alive = [False] * n
        self.pinned = set()
        self.res1 = set()              # tensors with t1 > 0
        self.used1 = 0.0
        self.used2 = 0.0
        self.last_access = [0.0] * n
        self.free_evict = False        # nothing waits for the demotion (DeepTM, DRL phase); it still uses bandwidth
        self.cursor = 0                # current op index (for Belady next use)

    def e_now(self):
        return self.e.now

    # ------------------------------------------------------------------ allocation
    def size(self, tid):
        return self.g.tensors[tid].nbytes

    def free1(self):
        return self.cap1 - self.used1

    def page(self, x):
        p = self.c.page
        return min(float(math.ceil(x / p) * p), float(x)) if x > 0 else 0.0

    def make_space(self, need, now, exclude=(), admit_key=None):
        """Evict Tier 1 data until `need` bytes are free. Victims are ordered by policy.victim_key (smallest
        first). With admit_key, only victims whose key is smaller than admit_key are evicted (Belady admission).
        Returns the free bytes after eviction."""
        if self.free1() >= need:
            return self.free1()
        pol = self.e.policy
        cands = [t for t in self.res1 if t not in exclude and t not in self.pinned]
        keyed = sorted((pol.victim_key(t), t) for t in cands)
        chunk = self.c.chunk
        if self.whole:
            # all-or-nothing request: do not evict anything when the victims cannot make enough room
            room = self.free1() + sum(self.t1[v] for key, v in keyed if admit_key is None or key < admit_key)
            if room < need:
                return self.free1()
        for key, v in keyed:
            short = need - self.free1()
            if short <= 0:
                break
            if admit_key is not None and not key < admit_key:
                break
            amt = self.t1[v] if self.whole else min(self.t1[v], math.ceil(short / chunk) * chunk)
            self.evict(v, amt, now)
        return self.free1()

    def evict(self, tid, amt, now):
        """Remove amt bytes of tid from Tier 1 (demotion / write-back)."""
        amt = min(amt, self.t1[tid])
        if amt <= 0:
            return now
        end = now
        if (self.discard_dead and not self.vertical and self.g.tensors[tid].kind != 'weight'
                and self.g.next_use(tid, self.cursor - 1) is None):
            self.st.freed_t1 += amt                # dead (not yet released) data: no demotion traffic
            self._sub1(tid, amt)
            return now
        if self.vertical:
            wb = self.dirty[tid] * (amt / self.t1[tid])
            if wb > 0:
                end = max(self.ch.hbm.transfer(now, wb, bg=True), self.ch.t2w.transfer(now, wb, bg=True))
                self.st.mig_t1_rd += wb
                self.st.mig_t2_wr += wb
                self.st.demoted += wb
                self.dirty[tid] -= wb
        else:
            e = max(self.ch.hbm.transfer(now, amt, bg=True), self.ch.t2w.transfer(now, amt, bg=True))
            if not self.free_evict:
                end = e
            self.st.mig_t1_rd += amt
            self.st.mig_t2_wr += amt
            self.st.demoted += amt
            self._add2(tid, amt)
        self._sub1(tid, amt)
        self.ready[tid] = max(self.ready[tid], end)
        return end

    def _add1(self, tid, amt):
        self.t1[tid] += amt
        self.used1 += amt
        if self.t1[tid] > 0:
            self.res1.add(tid)

    def _sub1(self, tid, amt):
        self.t1[tid] -= amt
        self.used1 -= amt
        if self.t1[tid] <= 1e-6:
            self.used1 -= self.t1[tid]
            self.t1[tid] = 0.0
            self.dirty[tid] = 0.0
            self.res1.discard(tid)

    def _add2(self, tid, amt):
        self.t2[tid] += amt
        self.used2 += amt
        if self.used2 > self.cap2 + 1:
            self.st.t2_overflow = max(self.st.t2_overflow, self.used2 - self.cap2)

    def _sub2(self, tid, amt):
        self.t2[tid] -= amt
        self.used2 -= amt

    # ------------------------------------------------------------------ placement of new data
    def write_result(self, tid, frac1, now):
        """Unit result leaving the unit (background write, no capacity is kept)."""
        size = self.size(tid)
        a = size * frac1
        b = size - a
        if a > 0:
            self.ch.hbm.transfer(now, a, bg=True)
            self.st.t1_wr += a
        if b > 0:
            self.ch.t2w.transfer(now, b, bg=True)
            self.st.t2_wr += b

    def place(self, tid, want1, now, write, exclude=(), admit_key=None, wfrac=1.0):
        """Create tid with `want1` bytes in Tier 1 (rest in Tier 2). write=True issues the output write traffic.
        Returns the completion time of the write."""
        size = self.size(tid)
        self.alive[tid] = True
        want1 = self.page(min(want1, size))
        if want1 > 0:
            self.make_space(want1, now, exclude, admit_key)
            fit = max(0.0, min(want1, self.free1()))
            if self.whole and fit < want1 and (self.vertical or self.cap2 - self.used2 >= size):
                fit = 0.0                          # does not fit as a whole -> Tier 2
            want1 = float(int(fit // self.c.page) * self.c.page) if fit < size else fit
        self._add1(tid, want1)
        if self.vertical:
            self._add2(tid, size)                  # home copy always allocated in Tier 2
            self.dirty[tid] = want1 if write else 0.0
            rest = size - want1
        else:
            rest = size - want1
            self._add2(tid, rest)
        end = now
        if write:
            if want1 > 0:
                end = max(end, self.ch.hbm.transfer(now, want1 * wfrac))
                self.st.t1_wr += want1 * wfrac
            if rest > 0:
                end = max(end, self.ch.t2w.transfer(now, rest * wfrac))
                self.st.t2_wr += rest * wfrac
        self.t1_ready[tid] = end
        self.ready[tid] = end
        return end

    def free(self, tid, rewrite=False):
        """Release tid. rewrite=True: the data is overwritten in place right away (no write-back)."""
        if not self.alive[tid]:
            return
        if self.t1[tid] > 0 and self.writeback_on_free and not rewrite:
            # Tier 1 has no lifetime information: data leaving it is written back to its Tier 2 home
            wb = self.dirty[tid] if self.vertical else self.t1[tid]
            if wb > 0:
                self.ch.hbm.transfer(self.e_now(), wb, bg=True)
                self.ch.t2w.transfer(self.e_now(), wb, bg=True)
                self.st.mig_t1_rd += wb
                self.st.mig_t2_wr += wb
                self.st.demoted += wb
        if self.t1[tid] > 0:
            self.st.freed_t1 += self.t1[tid]
            self._sub1(tid, self.t1[tid])
        if self.t2[tid] > 0:
            self._sub2(tid, self.t2[tid])
        self.alive[tid] = False
        self.pinned.discard(tid)

    # ------------------------------------------------------------------ movement
    def uncached(self, tid):
        """Bytes not in Tier 1 (horizontal: Tier 2 part; vertical: not cached)."""
        return self.size(tid) - self.t1[tid]

    def promote(self, tid, amt, now, exclude=(), admit_key=None, pin=False):
        """Copy amt bytes of tid from Tier 2 to Tier 1 (migration). Returns completion time."""
        amt = self.page(min(amt, self.uncached(tid)))
        if amt <= 0:
            return now
        self.make_space(amt, now, set(exclude) | {tid}, admit_key)
        if self.whole and self.free1() < amt:
            return now                             # cannot be promoted as a whole
        amt = min(amt, max(0.0, self.free1()))
        amt = float(int(amt // self.c.page) * self.c.page) if amt < self.uncached(tid) else amt
        if amt <= 0:
            return now
        ready = max(now, self.ready[tid])
        end = max(self.ch.t2r.transfer(ready, amt), self.ch.hbm.transfer(ready, amt))
        self.st.mig_t2_rd += amt
        self.st.mig_t1_wr += amt
        self.st.promoted += amt
        self._add1(tid, amt)
        if not self.vertical:
            self._sub2(tid, amt)
        self.t1_ready[tid] = max(self.t1_ready[tid], end)
        if pin:
            self.pinned.add(tid)
        return end

    def read_direct(self, tid, nfetch, now):
        """Horizontal demand read into CMEM: Tier 1 part over HBM, Tier 2 part over the Tier 2 read channel
        in parallel. nfetch = number of off-chip passes over the data (Alg. 2)."""
        ready = max(now, self.ready[tid])
        a = self.t1[tid] * nfetch
        b = (self.size(tid) - self.t1[tid]) * nfetch
        end = ready
        if a > 0:
            end = max(end, self.ch.hbm.transfer(max(ready, self.t1_ready[tid]), a))
            self.st.t1_rd += a
        if b > 0:
            end = max(end, self.ch.t2r.transfer(ready, b))
            self.st.t2_rd += b
        return end

    def read_tier1(self, tid, nfetch, ready):
        a = self.size(tid) * nfetch
        self.st.t1_rd += a
        return self.ch.hbm.transfer(max(ready, self.t1_ready[tid]), a)
