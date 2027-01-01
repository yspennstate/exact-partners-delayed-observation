"""Second finite enumeration of the last section.

Two coincident roots are followed for r visible ordinary levels, one hidden
level (mesh Q = 2) and one marked split. The base table is left at even
sites and right at odd sites, for both families. At an even site j both
directions are changed to right when the second visible array vanishes at
j/2 and j/2 - 1. For every pair of visible histories the expected score of
the changed table is compared with that of the base table, exactly.
"""
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F

# expected kernel, scaled by 4 so that all entries are integers
SAME = {(1, 1): 10, (1, -1): 6, (-1, 1): 6, (-1, -1): 10}
ADJ = {(1, 1): 1, (1, -1): 6, (-1, 1): 0, (-1, -1): 1}


@lru_cache(maxsize=None)
def arrays(index, levels):
    """Multiset of visible index arrays with multiplicities."""
    if levels == 0:
        return {((index, 1),): 1}
    out = Counter()
    for kids in ((2 * index, 2 * index), (2 * index - 1, 2 * index + 1)):
        left = arrays(kids[0], levels - 1)
        right = arrays(kids[1], levels - 1)
        for a, m in left.items():
            for b, n in right.items():
                total = Counter(dict(a))
                total.update(dict(b))
                out[tuple(sorted(total.items()))] += m * n
    return dict(out)


def profile(array):
    """Mean counts after the hidden level, scaled by 2."""
    p = Counter()
    for i, c in array:
        p[2 * i] += 2 * c
        p[2 * i - 1] += c
        p[2 * i + 1] += c
    return p


def score(p, z, t, sites):
    total = 0
    for j in sites:
        total += p[j] * z[j] * SAME[(t[j], t[j])]
        if j + 1 in t:
            total += p[j] * z[j + 1] * ADJ[(t[j], t[j + 1])]
            total += z[j] * p[j + 1] * ADJ[(t[j], t[j + 1])]
    return total


def main():
    totals = [0, 0, 0]
    print("r  history_pairs  strict_increases  strict_decreases")
    for r in range(4):
        data = arrays(0, r)
        pairs = up = down = 0
        for a, m in data.items():
            p = profile(a)
            for b, n in data.items():
                z = profile(b)
                second = dict(b)
                sites = range(min(min(p), min(z)) - 1, max(max(p), max(z)) + 2)
                base = {j: (-1 if j % 2 == 0 else 1) for j in sites}
                changed = dict(base)
                for j in sites:
                    if j % 2 == 0 and j // 2 not in second and j // 2 - 1 not in second:
                        changed[j] = 1
                before = score(p, z, base, sites)
                after = score(p, z, changed, sites)
                pairs += m * n
                up += m * n * (after > before)
                down += m * n * (after < before)
        print(r, pairs, up, down)
        totals = [totals[0] + pairs, totals[1] + up, totals[2] + down]
    print("total", *totals)


if __name__ == "__main__":
    main()
