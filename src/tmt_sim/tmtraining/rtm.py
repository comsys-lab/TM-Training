"""Request Timing Monitor (Sec. 4.1): per data label, the first T1 / T2 / T3 observed."""


class RequestTimingMonitor:
    def __init__(self):
        self.entries = {}          # label -> dict(T1, T2, T3, Tc, Tr, D, N, op)

    def measured(self, label):
        return label in self.entries

    def record(self, label, T1, T2, T3, d, n, opname):
        if label in self.entries:
            return False
        self.entries[label] = dict(T1=T1, T2=T2, T3=T3, Tc=T2 - T1, Tr=T3 - T1, D=d, N=n, op=opname)
        return True
