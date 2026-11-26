"""Helpers for the offline (oracle) policies: per-op prefetch budget from the HBM-only timeline."""


def _deadline(r):
    return r.T3 if r.stream else r.T2


def budget(ref_records, oid):
    """Time the op's operands may take to arrive without delaying it (HBM-only reference).
    Operands that fit in CMEM must arrive before T2, streamed operands before T3. Windows are made disjoint,
    [max(T1_j, deadline_{j-1}), deadline_j], so the budgets of consecutive ops never share Tier 2 bandwidth."""
    r = ref_records[oid]
    prev = _deadline(ref_records[oid - 1]) if oid > 0 else 0.0
    return max(0.0, _deadline(r) - max(r.T1, prev))


def candidate_inputs(policy, j):
    """Alive inputs of op j that are read from off-chip (not kept in CMEM from op j-1)."""
    g, ts, e = policy.g, policy.ts, policy.e
    op = g.ops[j]
    out, seen = [], set()
    for tid, role in op.inputs:
        if tid in seen or not ts.alive[tid]:
            continue
        seen.add(tid)
        prod = g.tensors[tid].producer
        if prod == j - 1 and e.keep_in_cmem(tid, j - 1):
            continue
        out.append((tid, e.nfetch(op, tid, role)))
    return out
