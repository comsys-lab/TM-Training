"""Per-chip operation graph (forward + backward) of transformer layer units.

Simulation unit: one layer (forward -> backward) executed in its own off-chip
address space. For every layer type the unit is instantiated `units` times back to back (warm-up + steady
state). Tensor sizes are chip-level (both cores); GEMM shapes are per core (the 2 cores split the batch).
"""
from dataclasses import dataclass, field

# Table 4 data labels (forward GEMM operands)
TABLE4_LABELS = {
    ('get_Q', 'in'): '0000', ('get_K', 'in'): '0000', ('get_V', 'in'): '0000',
    ('get_Q', 'w'): '0001', ('get_K', 'w'): '0010', ('get_V', 'w'): '0011',
    ('QxKT', 'in'): '0100', ('QxKT', 'w'): '0101',
    ('QxKTxV', 'in'): '0110', ('QxKTxV', 'w'): '0111',
    ('Concat_Linear', 'in'): '1000', ('Concat_Linear', 'w'): '1001',
    ('FF1', 'in'): '1010', ('FF1', 'w'): '1011',
    ('FF2', 'in'): '1110', ('FF2', 'w'): '1101',
}


@dataclass
class Tensor:
    tid: int
    name: str
    nbytes: int
    kind: str              # weight | act | grad | wgrad | mask
    rows: int              # split granularity (sequence rows, Fig. 7(b))
    unit: int
    initial: bool = False  # exists at the unit start
    uses: list = field(default_factory=list)   # op indices that read it (sorted)
    producer: int = -1
    counterpart: int = None   # unit result -> tensor it becomes in the neighbouring unit (placement rule)


@dataclass
class Op:
    oid: int
    name: str
    otype: str             # get_Q, QxKT, ..., igd_FF1, wgd_FF1, softmax, softmax_bwd, bwd_start
    phase: str             # fwd | bwd
    unit: int
    ltype: str             # layer type name (enc / dec)
    is_gemm: bool
    M: int = 0             # per core (rows of the input operand)
    K: int = 0
    N: int = 0
    repeat: int = 1        # batched matmul count per core (attention), 1 for linear layers
    inputs: list = field(default_factory=list)    # [(tid, role)] role in {in, w, acc, x}
    outputs: list = field(default_factory=list)   # [tid]
    flops: float = 0.0     # chip total

    def label(self, role):
        """Data label for the RTM: Table 4 for forward GEMMs, extended `(op, role)` for the rest."""
        base = self.otype.rsplit('_c', 1)[0] if self.otype.endswith('_c') else self.otype
        key = (base, role)
        lt = self.ltype
        if key in TABLE4_LABELS and self.phase == 'fwd':
            return f'{lt}:{TABLE4_LABELS[key]}' + (':cross' if self.otype.endswith('_c') else '')
        return f'{lt}:{self.otype}:{role}'


class Graph:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ops = []
        self.tensors = []
        self.unit_bounds = []          # (ltype, unit index within type, first op, last op, layer count)
        self._build()

    # ------------------------------------------------------------------ helpers
    def _t(self, name, nbytes, kind, unit, rows=None, initial=False):
        t = Tensor(len(self.tensors), name, int(nbytes), kind, rows or self.cfg.seq, unit, initial)
        self.tensors.append(t)
        return t.tid

    def _op(self, **kw):
        op = Op(oid=len(self.ops), **kw)
        self.ops.append(op)
        return op

    def _gemm(self, name, otype, unit, ltype, M, K, N, a, b, out_name, out_kind, repeat=1, out_rows=None):
        """Forward GEMM Y = A(MxK) . B(KxN) per core; returns output tensor id."""
        c = self.cfg
        y_bytes = M * N * repeat * c.cores * c.dtype
        y = self._t(out_name, y_bytes, out_kind, unit, rows=out_rows)
        op = self._op(name=name, otype=otype, phase='fwd', unit=unit, ltype=ltype, is_gemm=True,
                      M=M, K=K, N=N, repeat=repeat, inputs=[(a, 'in'), (b, 'w')], outputs=[y],
                      flops=2.0 * M * K * N * repeat * c.cores)
        self._fwd_gemms.append(op)
        return y

    def _elem(self, name, otype, unit, ltype, phase, inputs, outputs):
        return self._op(name=name, otype=otype, phase=phase, unit=unit, ltype=ltype, is_gemm=False,
                        inputs=inputs, outputs=outputs)

    # ------------------------------------------------------------------ build
    def _build(self):
        c = self.cfg
        gu = 0
        for lt in c.layer_types:
            for u in range(c.units):
                first = len(self.ops)
                self._build_unit(gu, lt)
                self.unit_bounds.append((lt['name'], u, first, len(self.ops) - 1, lt['count']))
                gu += 1
        for op in self.ops:
            for tid, _ in op.inputs:
                self.tensors[tid].uses.append(op.oid)
            for tid in op.outputs:
                if self.tensors[tid].producer < 0:
                    self.tensors[tid].producer = op.oid
        for t in self.tensors:
            t.uses = sorted(set(t.uses))

    def _build_unit(self, u, lt):
        c = self.cfg
        B, s, d, dt = c.chip_batch, c.seq, c.hidden, c.dtype
        bc = B // c.cores                        # sequences per core
        Mlin = s * bc                            # per-core rows of linear layers
        h, dh = c.per_chip_attention()
        dc = h * dh                              # attention inner dim on this chip
        fc = c.ffn // c.mp
        rules = c.tensor_rules
        ln = lt['name']
        pre = f'{ln}{u}.'
        self._fwd_gemms = []
        fwd_elems = []                           # (op, grad recipe)

        X = self._t(pre + 'X', s * B * d * dt, 'act', u, initial=True)
        E = None
        if 'cross' in lt['attention']:
            E = self._t(pre + 'Enc', s * B * d * dt, 'act', u, initial=True)

        def attention(tag, xq, xkv):
            outs = []
            for hh in range(h):
                ws = [self._t(f'{pre}W{n}{tag}_h{hh}', d * dh * dt, 'weight', u, rows=d, initial=True) for n in 'qkv']
                sfx = '_c' if tag == 'c' else ''
                Q = self._gemm(f'{pre}get_Q{tag}_h{hh}', 'get_Q' + sfx, u, ln, Mlin, d, dh, xq, ws[0], f'{pre}Q{tag}_h{hh}', 'act')
                K = self._gemm(f'{pre}get_K{tag}_h{hh}', 'get_K' + sfx, u, ln, Mlin, d, dh, xkv, ws[1], f'{pre}K{tag}_h{hh}', 'act')
                V = self._gemm(f'{pre}get_V{tag}_h{hh}', 'get_V' + sfx, u, ln, Mlin, d, dh, xkv, ws[2], f'{pre}V{tag}_h{hh}', 'act')
                if rules['store_scores']:
                    S = self._gemm(f'{pre}QxKT{tag}_h{hh}', 'QxKT' + sfx, u, ln, s, dh, s, Q, K, f'{pre}S{tag}_h{hh}', 'act', repeat=bc)
                    P = self._t(f'{pre}P{tag}_h{hh}', self.tensors[S].nbytes, 'act', u)
                else:   # softmax fused into the QxKT output: only P exists
                    S = None
                    P = self._gemm(f'{pre}QxKT{tag}_h{hh}', 'QxKT' + sfx, u, ln, s, dh, s, Q, K, f'{pre}P{tag}_h{hh}', 'act', repeat=bc)
                mask = None
                if rules['store_dropout_mask']:
                    mask = self._t(f'{pre}mask{tag}_h{hh}', self.tensors[P].nbytes // dt, 'mask', u)
                if S is not None:
                    sm = self._elem(f'{pre}softmax{tag}_h{hh}', 'softmax' + sfx, u, ln, 'fwd', [(S, 'x')],
                                    [P] + ([mask] if mask is not None else []))
                    fwd_elems.append((sm, S, P, mask))
                else:
                    if mask is not None:   # mask generated together with the fused softmax
                        self.ops[-1].outputs.append(mask)
                    fwd_elems.append((None, P, P, mask))
                O = self._gemm(f'{pre}QxKTxV{tag}_h{hh}', 'QxKTxV' + sfx, u, ln, s, s, dh, P, V, f'{pre}O{tag}_h{hh}', 'act', repeat=bc)
                outs.append(O)
            return outs

        xin = X
        for kind in lt['attention']:
            tag = 'c' if kind == 'cross' else ''
            Os = attention(tag, xin, E if kind == 'cross' else xin)
            Wo = self._t(f'{pre}Wo{tag}', dc * d * dt, 'weight', u, rows=dc, initial=True)
            # concat of the per-head outputs is the input operand of the Concat Linear GEMM
            Y = self._t(f'{pre}Y{tag}', Mlin * d * c.cores * dt, 'act', u)
            sfx = '_c' if tag == 'c' else ''
            op = self._op(name=f'{pre}Concat_Linear{tag}', otype='Concat_Linear' + sfx, phase='fwd', unit=u, ltype=ln,
                          is_gemm=True, M=Mlin, K=dc, N=d, inputs=[(o, 'in') for o in Os] + [(Wo, 'w')],
                          outputs=[Y], flops=2.0 * Mlin * dc * d * c.cores)
            self._fwd_gemms.append(op)
            xin = Y
        W1 = self._t(pre + 'W1', d * fc * dt, 'weight', u, rows=d, initial=True)
        W2 = self._t(pre + 'W2', fc * d * dt, 'weight', u, rows=fc, initial=True)
        H = self._gemm(pre + 'FF1', 'FF1', u, ln, Mlin, d, fc, xin, W1, pre + 'H', 'act')
        ffin = H
        if rules['store_gelu']:
            A = self._t(pre + 'A', self.tensors[H].nbytes, 'act', u)
            g = self._elem(pre + 'gelu', 'gelu', u, ln, 'fwd', [(H, 'x')], [A])
            fwd_elems.append((g, H, A, None))
            ffin = A
        Z = self._gemm(pre + 'FF2', 'FF2', u, ln, Mlin, fc, d, ffin, W2, pre + 'Z', 'act')
        self.tensors[Z].counterpart = X              # layer output = next layer's input

        grad = self._build_backward(u, lt, fwd_elems)
        for ftid, gtid in grad.items():
            ft = self.tensors[ftid]
            if ft.kind == 'weight':
                self.tensors[gtid].counterpart = ftid  # weight gradient stored with its weight
        self.tensors[grad[X]].counterpart = grad[Z]  # input gradient = lower layer's output gradient
        if E is not None and E in grad:
            self.tensors[grad[E]].counterpart = E

    def _build_backward(self, u, lt, fwd_elems):
        """Generic backward: for every forward GEMM Y = A.B (reverse order) igd dA = dY.B^T, wgd dB = A^T.dY.
        Gradients that several ops produce (dX, dEnc) are accumulated in place (role `acc`)."""
        c = self.cfg
        ln = lt['name']
        pre = f'{ln}{u}.'
        gb = c.tensor_rules['grad_bytes']
        grad = {}            # forward tid -> gradient tid
        started = set()      # gradients already written once

        Z = self._fwd_gemms[-1].outputs[0]
        dZ = self._t(pre + 'dZ', self.tensors[Z].nbytes // c.dtype * gb, 'grad', u)
        self._op(name=pre + 'bwd_start', otype='bwd_start', phase='bwd', unit=u, ltype=ln, is_gemm=False,
                 inputs=[], outputs=[dZ])
        grad[Z] = dZ
        started.add(dZ)

        elem_by_out = {}
        for (op, src, dst, mask) in fwd_elems:
            elem_by_out[dst] = (op, src, mask)

        def grad_of(tid, kind):
            if tid not in grad:
                t = self.tensors[tid]
                grad[tid] = self._t(f'{pre}d{t.name.split(".", 1)[1]}', t.nbytes // c.dtype * gb, kind, u,
                                    rows=t.rows)
            return grad[tid]

        def emit(name, otype, M, K, N, repeat, ins, out):
            g = out
            inputs = list(ins)
            if g in started:
                inputs.append((g, 'acc'))
            started.add(g)
            self._op(name=name, otype=otype, phase='bwd', unit=u, ltype=ln, is_gemm=True, M=M, K=K, N=N,
                     repeat=repeat, inputs=inputs, outputs=[g], flops=2.0 * M * K * N * repeat * c.cores)

        def ensure_elem_grad(tid):
            """If tid was produced by an element-wise forward op, emit its backward first."""
            if tid in elem_by_out and tid in grad:
                op, src, mask = elem_by_out.pop(tid)
                ins = [(grad[tid], 'x'), (tid, 'x')] + ([(mask, 'x')] if mask is not None else [])
                if op is None:     # fused softmax: dS replaces dP as the gradient seen by QxKT
                    t = self.tensors[tid]
                    dsrc = self._t(t.name.replace('.P', '.dS'), grad[tid] and self.tensors[grad[tid]].nbytes, 'grad', u)
                    otype = 'softmax' + ('_c' if t.name.split('.', 1)[1].startswith('Pc') else '') + '_bwd'
                    self._elem(t.name.replace('.P', '.softmax') + '_bwd', otype, u, ln, 'bwd', ins, [dsrc])
                    grad[tid] = dsrc
                else:
                    dsrc = grad_of(src, 'grad')
                    self._elem(op.name + '_bwd', op.otype + '_bwd', u, ln, 'bwd', ins, [dsrc])
                started.add(dsrc)

        for op in reversed(self._fwd_gemms):
            y = op.outputs[0]
            ensure_elem_grad(y)
            dY = grad[y]
            ins_a = [t for t, r in op.inputs if r == 'in']
            b = [t for t, r in op.inputs if r == 'w'][0]
            M, K, N, rep = op.M, op.K, op.N, op.repeat
            base = op.otype
            if len(ins_a) == 1:
                a = ins_a[0]
                dA = grad_of(a, 'grad')
                emit(op.name + '_igd', 'igd_' + base, M, N, K, rep, [(dY, 'in'), (b, 'w')], dA)
                kind_b = 'wgrad' if self.tensors[b].kind == 'weight' else 'grad'
                dB = grad_of(b, kind_b)
                emit(op.name + '_wgd', 'wgd_' + base, K, M, N, rep, [(a, 'in'), (dY, 'w')], dB)
                ensure_elem_grad(a)
            else:
                # Concat Linear: input is the concatenation of the per-head outputs
                dOs = [grad_of(a, 'grad') for a in ins_a]
                gid = dOs[0]
                # one GEMM produces all per-head gradients; model it as a single op with several outputs
                self._op(name=op.name + '_igd', otype='igd_' + base, phase='bwd', unit=u, ltype=ln, is_gemm=True,
                         M=M, K=N, N=K, inputs=[(dY, 'in'), (b, 'w')], outputs=dOs, flops=2.0 * M * K * N * c.cores)
                started.update(dOs)
                dB = grad_of(b, 'wgrad')
                emit(op.name + '_wgd', 'wgd_' + base, K, M, N, 1, [(a, 'in') for a in ins_a] + [(dY, 'w')], dB)
        return grad

    # ------------------------------------------------------------------ queries
    def next_use(self, tid, after_op):
        """First op index > after_op that reads tid (None if dead)."""
        uses = self.tensors[tid].uses
        lo, hi = 0, len(uses)
        while lo < hi:
            mid = (lo + hi) // 2
            if uses[mid] <= after_op:
                lo = mid + 1
            else:
                hi = mid
        return uses[lo] if lo < len(uses) else None

    def role_in(self, oid, tid):
        for t, r in self.ops[oid].inputs:
            if t == tid:
                return r
        return None

    def data_sizes(self, unit=0):
        """Unique bytes touched in forward / backward of one unit and the unit total."""
        fwd, bwd, allt = set(), set(), set()
        for op in self.ops:
            if op.unit != unit:
                continue
            touched = [t for t, _ in op.inputs] + list(op.outputs)
            (fwd if op.phase == 'fwd' else bwd).update(touched)
            allt.update(touched)
        size = lambda ts: sum(self.tensors[t].nbytes for t in ts)
        return size(fwd), size(bwd), size(allt)

    def summary(self):
        c = self.cfg
        rows = []
        total_iter = 0
        flops_iter = 0
        for (ln, ui, a, b, count) in self.unit_bounds:
            if ui != 0:
                continue
            gu = self.ops[a].unit
            f, bw, tot = self.data_sizes(gu)
            fl = sum(op.flops for op in self.ops[a:b + 1])
            rows.append(dict(layer_type=ln, count=count, fwd_GB=f / 1e9, bwd_GB=bw / 1e9, unit_GB=tot / 1e9,
                             unit_flops=fl))
            total_iter += tot * count
            flops_iter += fl * count
        return rows, total_iter, flops_iter
