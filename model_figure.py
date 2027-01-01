"""One sample of the random diagonal construction with two marked depths.

A square at depth n is the pair (a, b) of integers, 0 <= a, b < 2^n. Its
index along the diagonal x1 + x2 is a + b + 1. At each square one of the two
opposite pairs of children is chosen by a fair sign. At a marked depth the
left child is kept at an odd index and the right child at an even index, the
alternating table. The marked depths 1 and 4 are chosen for the picture and
are not those of the schedule in the theorem.
"""
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SEED = 7
DEPTH = 7
MARKS = (1, 4)


def children(a, b, sign):
    """Left child first."""
    if sign:  # lower left and upper right: indices 2j - 1 and 2j + 1
        return [(2 * a, 2 * b), (2 * a + 1, 2 * b + 1)]
    return [(2 * a, 2 * b + 1), (2 * a + 1, 2 * b)]  # both of index 2j


def build(marks, rng_seed):
    rng = random.Random(rng_seed)
    levels = [[(0, 0)]]
    for n in range(DEPTH):
        new = []
        for a, b in levels[-1]:
            pair = children(a, b, rng.random() < 0.5)
            if n in marks:
                j = a + b + 1
                new.append(pair[1] if j % 2 == 0 else pair[0])
            else:
                new.extend(pair)
        levels.append(new)
    return levels


def main():
    levels = build(MARKS, SEED)
    for n, squares in enumerate(levels):
        assert len(squares) == 2 ** (n - sum(m < n for m in MARKS))

    counts = {}
    for a, b in levels[DEPTH]:
        counts[a + b + 1] = counts.get(a + b + 1, 0) + 1
    print("squares at depth", DEPTH, ":", len(levels[DEPTH]))
    print("occupied indices:", len(counts))
    print("indices with two or more squares:", sum(c >= 2 for c in counts.values()))
    print("squares at those indices:", sum(c for c in counts.values() if c >= 2))

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "font.family": "serif",
                         "mathtext.fontset": "cm"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.8, 2.9),
                                      gridspec_kw={"width_ratios": [1, 1.15]})
    for depth, shade in ((2, "0.88"), (4, "0.72"), (DEPTH, "black")):
        side = 2.0 ** -depth
        for a, b in levels[depth]:
            left.add_patch(Rectangle((a * side, b * side), side, side,
                                     facecolor=shade, edgecolor="none"))
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)
    left.set_aspect("equal")
    left.set_xticks([0, 1])
    left.set_yticks([0, 1])
    left.set_xlabel(r"$x_1$")
    left.set_ylabel(r"$x_2$")

    index = sorted(counts)
    right.bar(index, [counts[j] for j in index], width=1.0,
              color=["black" if counts[j] >= 2 else "0.62" for j in index])
    right.set_xlim(0, 2 ** (DEPTH + 1))
    right.set_xlabel(r"index $j=2^{7}(x_1+x_2)$ of a centre")
    right.set_ylabel("number of squares")
    right.set_yticks(range(0, max(counts.values()) + 1))
    fig.tight_layout()
    fig.savefig("fig_model.pdf", metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main()
