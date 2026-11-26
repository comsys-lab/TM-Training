"""HBM-only baseline: a single 32 GB HBM (normalization reference)."""
from ..core.policy_base import Policy


class HBMOnly(Policy):
    name = 'hbm_only'

    def capacities(self):
        return self.c.total_capacity, 0.0

    def initial_t1(self, tid):
        return self.g.tensors[tid].nbytes

    def output_t1(self, tid, oid, now):
        return self.g.tensors[tid].nbytes

    def write_result(self, tid, oid, now):
        self.ts.write_result(tid, 1.0, now)
