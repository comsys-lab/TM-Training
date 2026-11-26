"""Bandwidth channels: transfer time = bytes / bandwidth (analytical SSD model).

A channel keeps its busy intervals of foreground traffic. A transfer that becomes ready at time t is served in the earliest idle
gaps after t (it may be split over several gaps), so a later-issued but earlier-ready request (e.g. a
prefetch issued after an earlier op's output write) is not blocked behind it. Requests of the same ready time
are served in issue order (FIFO).
"""
import bisect


class Channel:
    def __init__(self, name, bandwidth):
        self.name = name
        self.bw = float(bandwidth)
        self.starts = []
        self.ends = []
        self.bytes = 0.0
        self.busy = 0.0          # foreground busy time
        self.bg_busy = 0.0       # background (drains in idle time, see engine unit accounting)

    def transfer(self, ready, nbytes, bg=False):
        """Serve nbytes starting no earlier than `ready`; returns the completion time.
        bg=True: background traffic (results leaving the unit, demotions / write-backs). It does not block
        foreground requests; it drains in idle time and the engine extends a unit if the idle time of the
        channel in that unit is not enough (bandwidth is conserved). Returns a nominal completion time."""
        if nbytes <= 0:
            return ready
        if bg:
            self.bytes += nbytes
            self.bg_busy += nbytes / self.bw
            return ready + nbytes / self.bw
        self.bytes += nbytes
        rem = nbytes / self.bw
        self.busy += rem
        t = ready
        st, en = self.starts, self.ends
        i = bisect.bisect_right(en, t)       # first interval ending after t
        pieces = []
        while rem > 0:
            if i < len(st) and st[i] <= t:
                t = max(t, en[i])
                i += 1
                continue
            gap_end = st[i] if i < len(st) else float('inf')
            use = min(rem, gap_end - t)
            if use > 0:
                pieces.append((t, t + use))
                rem -= use
                t += use
            if rem > 0 and i < len(st):
                t = max(t, en[i])
                i += 1
        for s, e in pieces:
            self._insert(s, e)
        return t

    def _insert(self, s, e):
        st, en = self.starts, self.ends
        i = bisect.bisect_left(st, s)
        # merge with previous / next when touching
        if i > 0 and en[i - 1] >= s - 1e-15:
            i -= 1
            s = st[i]
            e = max(e, en[i])
            del st[i], en[i]
        while i < len(st) and st[i] <= e + 1e-15:
            e = max(e, en[i])
            del st[i], en[i]
        st.insert(i, s)
        en.insert(i, e)

    def prune(self, before):
        """Drop intervals that end before `before` (no future request is ready earlier)."""
        i = bisect.bisect_left(self.ends, before)
        if i > 0:
            del self.starts[:i], self.ends[:i]


class Channels:
    """HBM (read + write shared) and the Tier 2 read / write directions (PCIe full duplex)."""

    def __init__(self, cfg):
        self.hbm = Channel('hbm', cfg.bw1)
        self.t2r = Channel('t2_read', cfg.bw2_read)
        if cfg.full_duplex:
            self.t2w = Channel('t2_write', cfg.bw2_write)
        else:
            self.t2w = self.t2r
        self.all = [self.hbm, self.t2r] + ([self.t2w] if self.t2w is not self.t2r else [])

    def prune(self, before):
        for ch in self.all:
            ch.prune(before)
