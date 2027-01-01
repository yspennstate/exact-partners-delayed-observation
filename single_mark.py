"""Scores of direction tables at one marked split.

Two coincident or neighbouring squares, d ordinary levels before the mark,
mesh Q = 2^d. The mean count arrays are tents p and z. A table assigns a
direction +1 (right) or -1 (left) to every site of each family. The expected
kernel after the marked split is the table of the upper bound section.

The maximum over all tables is found exactly by dynamic programming along the
sites, and for d <= 2 it is compared with full enumeration. Exact rational
arithmetic throughout.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAME = {(1, 1): F(5, 2), (1, -1): F(3, 2), (-1, 1): F(3, 2), (-1, -1): F(5, 2)}
# first argument: direction at the left site, second: at the right site
ADJ = {(1, 1): F(1, 4), (1, -1): F(3, 2), (-1, 1): F(0), (-1, -1): F(1, 4)}
STATES = list(product((1, -1), repeat=2))


@lru_cache(maxsize=None)
def tent(j, r, q):
    return max(F(0), 1 - abs(F(j, q) - r))


def site_range(offset, q):
    return range(min(0, offset) * q - q, max(0, offset) * q + q + 1)


def score(sites, t, u, offset, q):
    total = F(0)
    for k, j in enumerate(sites):
        pj, zj = tent(j, 0, q), tent(j, offset, q)
        total += pj * zj * SAME[(t[k], u[k])]
        if k + 1 < len(sites):
            pn, zn = tent(j + 1, 0, q), tent(j + 1, offset, q)
            total += pj * zn * ADJ[(t[k], u[k + 1])]
            total += zj * pn * ADJ[(u[k], t[k + 1])]
    return total


def maximum(offset, q):
    sites = list(site_range(offset, q))
    best = {s: tent(sites[0], 0, q) * tent(sites[0], offset, q) * SAME[s] for s in STATES}
    for j, jn in zip(sites, sites[1:]):
        pj, zj = tent(j, 0, q), tent(j, offset, q)
        pn, zn = tent(jn, 0, q), tent(jn, offset, q)
        best = {
            (tn, un): pn * zn * SAME[(tn, un)]
            + max(best[(t, u)] + pj * zn * ADJ[(t, un)] + zj * pn * ADJ[(u, tn)]
                  for t, u in STATES)
            for tn, un in STATES
        }
    return max(best.values())


def alternating(offset, q):
    sites = list(site_range(offset, q))
    t = [1 if j % 2 == 0 else -1 for j in sites]
    return score(sites, t, t, offset, q)


def enumerate_all(offset, q):
    """All tables on the nonzero sites of the two tents."""
    sites = list(site_range(offset, q))
    sp = [k for k, j in enumerate(sites) if tent(j, 0, q) > 0]
    sz = [k for k, j in enumerate(sites) if tent(j, offset, q) > 0]
    values = []
    for tp in product((1, -1), repeat=len(sp)):
        t = [1] * len(sites)
        for k, v in zip(sp, tp):
            t[k] = v
        for up in product((1, -1), repeat=len(sz)):
            u = [1] * len(sites)
            for k, v in zip(sz, up):
                u[k] = v
            values.append(score(sites, t, u, offset, q))
    return values


def base_energy(offset):
    return {0: 4, 1: 1}[abs(offset)] if abs(offset) <= 1 else 0


def main():
    total = 0
    for q in (1, 2, 4):
        for offset in (-2, -1, 0, 1, 2):
            values = enumerate_all(offset, q)
            total += len(values)
            assert max(values) == maximum(offset, q)
    print("tables enumerated for Q = 1, 2, 4 and offsets -2..2:", total)

    sites = list(site_range(0, 2))
    alt = alternating(0, 2)
    reversed_at_zero = [(-1 if j == 0 else (1 if j % 2 == 0 else -1)) for j in sites]
    rev = score(sites, reversed_at_zero, reversed_at_zero, 0, 2)
    print("Q=2, coincident roots, in sixteenths: alternating", alt * 16,
          "reversed at zero", rev * 16, "maximum", maximum(0, 2) * 16)

    ds = list(range(1, 11))
    series = {}
    print("d  offset  (max/(Q I) - 2/3) 4^d   (alternating/(Q I) - 2/3) 4^d")
    for offset in (0, 1):
        best, alt = [], []
        for d in ds:
            q = 2 ** d
            qi = q * base_energy(offset)
            e_max = (maximum(offset, q) / qi - F(2, 3)) * q * q
            e_alt = (alternating(offset, q) / qi - F(2, 3)) * q * q
            best.append(e_max)
            alt.append(e_alt)
            print(d, offset, e_max, e_alt)
        series[offset] = best, alt

    # control: one direction at every site
    q = 2 ** ds[-1]
    sites = list(site_range(0, q))
    constant = [1] * len(sites)
    value = score(sites, constant, constant, 0, q) / (4 * q)
    print("constant table, coincident squares, d =", ds[-1], ": score/(Q I) =", float(value))

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "font.family": "serif",
                         "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.6), sharex=True)
    names = ("coincident squares", "neighbouring squares")
    for offset, ax in zip((0, 1), axes):
        best, alt = series[offset]
        ax.plot(ds, [float(v) for v in best], "o-", color="black", ms=4, label="largest over tables")
        ax.plot(ds, [float(v) for v in alt], "s--", color="0.45", ms=4, label="alternating table")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set_title(names[offset], fontsize=9)
        ax.set_xlabel(r"hidden levels $d$")
    axes[0].set_ylabel(r"$4^{d}\,(\mathrm{score}/(QI)-2/3)$")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig("fig_single_mark.pdf", metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main()
