"""Placement policy interface. All architectures share the engine; only these hooks differ."""
INF = float('inf')


class Policy:
    name = 'base'
    vertical = False
    whole_tensor = False         # True: no data splitting, tensors are placed / moved as a whole
    lifetime_aware = False       # True: evicted data that is never read again is dropped, not demoted
    writeback_on_free = False    # True: data released while in Tier 1 is written back to Tier 2 (cache)
    replacement = 'lru'          # lru | belady
    belady_admission = False     # evict only victims whose next use is later than the incoming data's
    needs_reference = False      # uses the HBM-only timeline (oracle)

    def __init__(self, eng):
        self.e = eng
        self.g = eng.g
        self.c = eng.c
        self.boost = getattr(eng, 'boost', None) or {}   # offline refinement (oracle policies)

    def attach(self, ts):
        self.ts = ts

    # ------------------------------------------------------------------ capacities
    def capacities(self):
        c = self.c
        return c.tier1_capacity, c.total_capacity - c.tier1_capacity

    def is_hot(self, tid):
        return len(self.g.tensors[tid].uses) > self.c.hot_reuse

    # ------------------------------------------------------------------ replacement
    def victim_key(self, tid):
        """Smaller key = evicted first."""
        if self.replacement == 'lru':
            return self.ts.last_access[tid]
        nu = self.g.next_use(tid, self.ts.cursor)
        if nu is None:   # never read again: droppable data first, then weights (they must be written back)
            return -1e18 if self.g.tensors[tid].kind == 'weight' else -INF
        return -nu

    def admit_key(self, tid, oid):
        if not self.belady_admission:
            return None
        nu = self.g.next_use(tid, oid)
        return -INF if nu is None else -nu

    def protect(self, i):
        """Tensors that must not be evicted while ops i..i+lookahead are being prepared."""
        out = set()
        ops = self.g.ops
        for j in range(i, min(len(ops), i + self.c.lookahead + 1)):
            out.update(t for t, _ in ops[j].inputs)
        return out

    # ------------------------------------------------------------------ hooks
    def unit_start(self, unit, now):
        """Place the tensors that exist at the unit start (weights, layer input). No traffic."""
        init = [t for t in self.g.tensors if t.unit == unit and t.initial]
        init.sort(key=lambda t: t.uses[0] if t.uses else 1 << 60)
        for t in init:
            want1 = self.start_t1(t.tid)
            if not self.vertical:
                # "If Tier 2 lacks sufficient space, the system places the remaining data in Tier 1"
                room2 = self.ts.cap2 - self.ts.used2
                want1 = max(want1, t.nbytes - max(0.0, room2))
            self.ts.place(t.tid, want1, now, write=False)
            self.ts.last_access[t.tid] = now

    def initial_t1(self, tid):
        """Tier 1 bytes of persistent data (weights) at the start: all in Tier 2 by default (Sec. 2)."""
        return 0.0

    def start_t1(self, tid):
        """Tier 1 bytes of a tensor that exists at the unit start. Weights follow the initial placement rule;
        activations crossing layers (X = previous layer's Z, encoder output) were written by the previous unit,
        so they follow the output placement rule."""
        t = self.g.tensors[tid]
        if t.kind == 'weight' or not t.uses:
            return self.initial_t1(tid)
        return self.output_t1(tid, t.uses[0] - 1, 0.0)

    def output_t1(self, tid, oid, now):
        return 0.0

    def write_result(self, tid, oid, now):
        """Unit results leave the unit: layer output Z (= next layer's X), input gradient dX (= lower layer's
        dZ), weight gradients dW (stored with their weight). They are written where the counterpart tensor is
        placed at the start of a unit (initial placement rule), as background traffic."""
        t = self.g.tensors[tid]
        cp = t.counterpart
        if cp is None:
            frac = 0.0
        elif self.vertical and self.g.tensors[cp].kind == 'weight':
            frac = 0.0                         # vertical: weight gradients go to their Tier 2 home
        else:
            frac = min(1.0, self.start_t1(cp) / max(1, self.g.tensors[cp].nbytes))
        self.ts.write_result(tid, frac, now)

    def before_op(self, i, now):
        pass

    def read(self, tid, nfetch, now, oid):
        return self.ts.read_direct(tid, nfetch, now)

    def on_access(self, tid, oid, now):
        self.ts.last_access[tid] = now

    def on_timing(self, oid, T1, T2, T3):
        pass

    def after_op(self, oid, now):
        pass
