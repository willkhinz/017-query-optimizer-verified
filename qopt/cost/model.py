from __future__ import annotations
import json
import math
import os
from dataclasses import dataclass, asdict, fields

DEFAULTS_PATH = os.path.join(os.path.dirname(__file__), "constants.json")


@dataclass
class CostConsts:
    scan_row: float = 1.0e-7
    filter_row: float = 2.0e-7
    hash_build_row: float = 3.0e-7
    hash_probe_row: float = 4.0e-7
    out_row: float = 1.0e-7
    nl_pair: float = 2.0e-7
    sort_elem_log: float = 5.0e-8   # * n*log2(n)
    merge_row: float = 2.0e-7
    agg_in_row: float = 3.0e-7
    agg_group_out: float = 5.0e-7
    index_probe: float = 2.0e-6
    index_match: float = 2.0e-7

    def save(self, path=DEFAULTS_PATH):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @classmethod
    def load(cls, path=DEFAULTS_PATH):
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            valid = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in d.items() if k in valid})
        return cls()


def nlogn(n):
    return n * math.log2(max(2.0, n))


class CostModel:
    """Analytic cost model over estimated cardinalities; constants are fitted
    against measured engine times by qopt.cost.calibrate."""

    def __init__(self, consts: CostConsts | None = None):
        self.c = consts or CostConsts.load()

    # --- operator costs given ESTIMATED input/output cards ---
    def scan(self, card):
        return self.c.scan_row * card

    def index_scan(self, probes, matches):
        return self.c.index_probe * max(1, probes) + self.c.index_match * matches

    def filter(self, in_card):
        return self.c.filter_row * in_card

    def project(self, out_card):
        return self.c.out_row * out_card

    def hash_join(self, l_card, r_card, out_card):
        return (self.c.hash_build_row * r_card +
                self.c.hash_probe_row * l_card +
                self.c.out_row * out_card)

    def nl_join(self, l_card, r_card, out_card):
        return (self.c.nl_pair * l_card * r_card +
                self.c.out_row * out_card)

    def sort(self, card):
        return self.c.sort_elem_log * nlogn(card)

    def merge_join(self, l_card, r_card, out_card):
        return (self.c.merge_row * (l_card + r_card) +
                self.c.out_row * out_card)

    def aggregate(self, in_card, groups):
        return self.c.agg_in_row * in_card + self.c.agg_group_out * groups

    def distinct(self, in_card, out_card):
        return self.c.hash_probe_row * in_card + self.c.out_row * out_card

    def limit(self, in_card):
        return self.c.filter_row * min(in_card, 1e9) * 1e-3
