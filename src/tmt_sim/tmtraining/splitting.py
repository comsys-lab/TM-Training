"""Sequence-wise data splitting (Sec. 4.3, Fig. 7(b)).

The MXU produces the rows of the output in sequence order, so the DMA controller writes the first r fraction
(whole sequence rows) to Tier 1 and the rest to Tier 2 without extra hardware. The Tier 1 part of a tensor is
therefore the leading `round(r * rows)` rows."""
import math


def tier1_bytes(nbytes, rows, r):
    if r <= 0:
        return 0.0
    if r >= 1:
        return float(nbytes)
    k = math.ceil(r * rows - 1e-9)
    return float(nbytes) * k / rows
