"""TM-Training (Sec. 3-4): RTM + DPM + data splitting on a horizontally-tiered memory.

- The first occurrence of every data label is measured (T1, T2, T3) and its split ratio is derived with
  Algorithms 1-3. Later data with the same label (other heads, later layers) use the stored ratio.
- Output data: the leading r part goes to Tier 1, the rest straight to Tier 2. Unknown label -> Tier 1.
- Existing data (weights, layer input): before use, the missing part of r x size is promoted proactively and
  pinned until used (promoted-but-unused data is not evicted).
- Tier 1 eviction: LRU (TM-Training) or Belady (TM-Training_Off), proactively above a watermark.
"""
from ..baseline.oracle import candidate_inputs
from ..core.policy_base import Policy
from . import dpm
from .rtm import RequestTimingMonitor
from .splitting import tier1_bytes

FIRST_ATTN = ('get_Q', 'get_K', 'get_V')


class TMTraining(Policy):
    name = 'tm_training'
    replacement = 'lru'

    def attach(self, ts):
        super().attach(ts)
        self.rtm = RequestTimingMonitor()
        self.ratio = {}            # label -> final split ratio
        self.ratio_info = {}       # label -> (r_approx, r_final)
        self.done = -1
        self.onchip_scale = getattr(self.e, 'onchip_scale', 1.0)
        # Sec. 3.1: the first instance of a pattern differs (cold CMEM); repetition starts from the subsequent
        # operations. Labels that repeat within a layer are therefore measured at their 2nd occurrence.
        self.occ_seen = {}
        if self.c.rtm_skip_cold:
            cnt = {}
            first_of_type = {}
            for op in self.g.ops:
                first_of_type.setdefault(op.ltype, op.unit)
                if op.unit != first_of_type[op.ltype]:
                    continue
                for _, role in op.inputs:
                    lb = op.label(role)
                    cnt[lb] = cnt.get(lb, 0) + 1
            self.measure_at = {lb: (2 if n >= 2 else 1) for lb, n in cnt.items()}
        else:
            self.measure_at = {}

    # ------------------------------------------------------------------ replacement
    def victim_key(self, tid):
        """LRU among live data; data without a later request (known from the op sequence) goes first."""
        if self.replacement != 'lru':
            return super().victim_key(tid)
        live = self.g.tensors[tid].kind == 'weight' or self.g.next_use(tid, self.ts.cursor - 1) is not None
        return (1 if live else 0, self.ts.last_access[tid])

    # ------------------------------------------------------------------ labels
    def next_label(self, tid, oid):
        j = self.g.next_use(tid, oid)
        if j is None:
            return None, None
        return self.g.ops[j].label(self.g.role_in(j, tid)), j

    def target_t1(self, tid, label):
        t = self.g.tensors[tid]
        if label is None:
            return 0.0
        if self.is_hot(tid):
            return float(t.nbytes)           # hot data -> Tier 1
        r = self.ratio.get(label)
        if r is None:
            return float(t.nbytes)           # split ratio not obtained yet: Tier 1
        return tier1_bytes(t.nbytes, t.rows, r)

    # ------------------------------------------------------------------ placement
    def unit_start(self, unit, now):
        self.first_attn = set()
        for op in self.g.ops:
            if op.unit == unit and op.phase == 'fwd' and op.otype in FIRST_ATTN and op.name.endswith('_h0'):
                self.first_attn.update(t for t, _ in op.inputs)
                if op.otype == 'get_V':
                    break
        super().unit_start(unit, now)

    def start_t1(self, tid):
        t = self.g.tensors[tid]
        if t.kind != 'weight' and tid in self.first_attn and not self._known(tid):
            return float(t.nbytes)
        return super().start_t1(tid)

    def _known(self, tid):
        t = self.g.tensors[tid]
        return bool(t.uses) and self.g.ops[t.uses[0]].label(self.g.role_in(t.uses[0], tid)) in self.ratio

    def initial_t1(self, tid):
        t = self.g.tensors[tid]
        label = self.g.ops[t.uses[0]].label(self.g.role_in(t.uses[0], tid)) if t.uses else None
        if label in self.ratio:
            return self.target_t1(tid, label)
        # "the system stores the data required for the first self-attention in Tier 1 at the onset"
        return float(t.nbytes) if tid in self.first_attn else 0.0

    def output_t1(self, tid, oid, now):
        label, _ = self.next_label(tid, oid)
        want = self.target_t1(tid, label)
        if self.c.tm_output_ratio == 'max':
            # the op sequence is known: store the largest share any later request of this data needs, so that
            # no part has to be promoted afterwards
            t = self.g.tensors[tid]
            for j in t.uses:
                if j > oid:
                    want = max(want, self.target_t1(tid, self.g.ops[j].label(self.g.role_in(j, tid))))
        return want

    def before_op(self, i, now):
        last = min(len(self.g.ops) - 1, i + self.c.lookahead)
        for j in range(max(i, self.done + 1), last + 1):
            prot = self.protect(i)
            op = self.g.ops[j]
            for tid, nf in candidate_inputs(self, j):
                label = op.label(self.g.role_in(j, tid))
                short = self.target_t1(tid, label) - self.ts.t1[tid]
                if short > self.c.page:
                    self.ts.promote(tid, short, now, exclude=prot, admit_key=self.admit_key(tid, j - 1),
                                    pin=self.c.pin_promoted)
        self.done = max(self.done, last)

    def on_access(self, tid, oid, now):
        super().on_access(tid, oid, now)
        self.ts.pinned.discard(tid)

    def after_op(self, oid, now):
        ts = self.ts
        if ts.used1 > self.c.watermark * ts.cap1:
            ts.make_space(ts.cap1 * (1 - self.c.watermark), now, self.protect(oid + 1))

    # ------------------------------------------------------------------ RTM / DPM
    def on_timing(self, oid, T1, T2, T3):
        """RTM records the first T1/T2/T3 of every label; the DPM derives its split ratio.
        All operands of an op share its window and the Tier 2 channel, so Alg. 1 / 3 use D = the op's total
        off-chip operand volume (hot data, which stays in Tier 1, and CMEM-resident data excluded) and the
        resulting ratio applies to every label of the op (interpretation of this simulator)."""
        op = self.g.ops[oid]
        c = self.c
        todo = []
        for tid, role in op.inputs:
            lb = op.label(role)
            if self.rtm.measured(lb):
                continue
            k = self.occ_seen.get(lb, 0) + 1
            self.occ_seen[lb] = k
            if k >= self.measure_at.get(lb, 1):
                todo.append((tid, role))
        if not todo:
            return
        kept = self.e.kept_now
        d_op = sum(self.g.tensors[t].nbytes * self.e.nfetch(op, t, r) for t, r in op.inputs
                   if t not in kept and not self.is_hot(t))
        for tid, role in todo:
            label = op.label(role)
            if self.rtm.measured(label):
                continue
            t = self.g.tensors[tid]
            n = self.e.nfetch(op, tid, role)
            self.rtm.record(label, T1, T2, T3, t.nbytes, n, op.name)
            ent = self.rtm.entries[label]
            ent['D_op'] = d_op
            r0 = dpm.split_ratio(ent['Tc'], max(d_op, 1.0), c.bw1, c.bw2_read * c.tm_bw_margin)
            base = dpm.BaselineEnergy(c, t.nbytes, n, ent['Tr'], role == 'w', op.N if op.is_gemm else 0,
                                      (op.M * op.K * op.N * op.repeat * c.cores) if op.is_gemm else 0,
                                      self.onchip_scale)
            work = op.flops if op.flops > 0 else 1.0
            r = dpm.adjust_ratio(c, r0, ent['Tc'], base, work, self.onchip_scale, d_op=max(d_op, 1.0))
            self.ratio[label] = r
            self.ratio_info[label] = (r0, r)


class TMTrainingOff(TMTraining):
    """Sensitivity (Fig. 14): TM-Training with the offline-optimal (Belady) replacement."""
    name = 'tm_training_off'
    replacement = 'belady'
