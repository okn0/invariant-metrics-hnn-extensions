"""Checks of invariant HNN lengths, using integer units throughout.

The interval calculation is for cyclic base groups, with one stable letter.
It is compared with a quotient formula for a full associated subgroup, the
Britton normal form and finite quotients for proper subgroups, and minimum
deletion in a two-generator free group for a trivial base.
"""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations, product
from math import gcd, inf

T, U = "t", "u"


def words(alphabet, depth):
    for k in range(depth + 1):
        yield from product(alphabet, repeat=k)


def cyclic_costs(n):
    return [2 * min(x, n - x) for x in range(n)]


def solver(n, costs, edge, anchors):
    assert all(costs[x] == costs[y] for x, y in edge)
    for x, y in edge:
        for s, c in anchors:
            for z, d in anchors:
                assert costs[(s + y - x - z) % n] <= c + d

    @lru_cache(maxsize=50000)
    def table(w):
        if not w:
            return (0,) + (inf,) * (n-1)
        v = [inf] * n
        if len(w) == 1:
            a, = w
            if a in (T, U):
                for x, y in edge:
                    for s, r in anchors:
                        b = ((1 if a == T else -1) * (s + y - x)) % n
                        v[b] = min(v[b], r)
            else:
                v[a] = 0
            return tuple(v)
        for k in range(1, len(w)):
            left, right = table(w[:k]), table(w[k:])
            for x, a in enumerate(left):
                if a < inf:
                    for y, b in enumerate(right):
                        if b < inf:
                            i = (x + y) % n
                            v[i] = min(v[i], a + b)
        if (w[0], w[-1]) in ((T, U), (U, T)):
            mid = table(w[1:-1])
            for a, b in edge:
                x, y = (a, b) if w[0] == T else (b, a)
                v[y] = min(v[y], min(c + costs[(i - x) % n]
                                     for i, c in enumerate(mid)))
        return tuple(v)

    def norm(w):
        return min(p + q for p, q in zip(table(w), costs, strict=True))
    return norm


def evaluate(w, n, sign=-1):
    x = k = 0
    for a in w:
        if a in (T, U):
            k += (1 if a == T else -1)
        else:
            x += (sign if k % 2 else 1) * a
    return x % n, k


def check_semidirect():
    # G=C_n, phi=-1. For nonzero exponent k, one occurrence of t can
    # shift the base coordinate by any element of (1-phi)G by conjugation.
    # The quotient G/(1-phi)G times Z gives the opposite bound.
    tested = 0
    for n in (3, 4, 5, 6, 8):
        price = cyclic_costs(n)
        edge = tuple((x, (-x) % n) for x in range(n))
        displacement = max(price[2 * x % n] for x in range(n))
        for r in (displacement // 2, displacement + 1):
            norm = solver(n, price, edge, [(0, r)])
            for w in words((1, n-1, T, U), 6):
                x, k = evaluate(w, n)
                expected = (price[x] if k == 0 else
                            r * abs(k) + 2 * (x % gcd(2, n)))
                assert norm(w) == expected, (n, r, w, norm(w), expected)
                tested += 1
    print("full associated subgroup", tested)


def britton_base(w, n, subgroup):
    # The partially defined map is inversion on the listed subgroup.
    result = [0]
    for letter in w:
        if letter in (T, U):
            if (len(result) >= 3 and result[-2] != letter
                    and result[-1] in subgroup):
                x = result.pop()
                result.pop()
                result[-1] = (result[-1] - x) % n
            else:
                result.extend((letter, 0))
        else:
            result[-1] = (result[-1] + letter) % n
    return result[0] if len(result) == 1 else None


def finite_lower(n, price, anchors):
    # In the dihedral quotient use Dijkstra on the Cayley graph with all
    # conjugates of the paid letters. Every edge is reversible.
    steps = [(x, 0, c) for x, c in enumerate(price)]
    for s, r in anchors:
        steps += [((sign*s + 2*h) % n, 1, r)
                  for sign in (1, -1) for h in range(n)]
    dist = {(0, 0): 0}
    todo = [(0, 0, 0)]
    while todo:
        d, i, j = heappop(todo)
        if d != dist[i, j]:
            continue
        for x, y, c in steps:
            v = (i + (-1)**j * x) % n, j ^ y
            if d + c < dist.get(v, inf):
                dist[v] = d + c
                heappush(todo, (d + c, *v))
    return dist


def check_proper():
    count = old = sharp = 0
    for n, step in ((4, 2), (6, 2), (8, 2), (9, 3)):
        price = cyclic_costs(n)
        subgroup = tuple(range(0, n, step))
        edge = tuple((a, -a % n) for a in subgroup)
        anchors = ((0, n//2), (1, n//2+1))
        norm = solver(n, price, edge, anchors)
        lower = finite_lower(n, price, anchors)
        for x in range(n):
            target = min(r + price[(s + y - a - x) % n]
                         for a, y in edge for s, r in anchors)
            assert norm((T, (-x) % n)) == target
        for w in words((1, n-1, step, T, U), 5):
            length = norm(w)
            x, k = evaluate(w, n)
            bound = max(lower[x, k % 2], abs(k) * min(c for _, c in anchors))
            assert length >= bound
            sharp += int(length == bound)
            result = britton_base(w, n, subgroup)
            assert (result == 0) == (length == 0)
            if result is not None:
                assert length == price[result]
                old += 1
            inv = tuple((U if a == T else T if a == U else (-a) % n)
                        for a in reversed(w))
            assert length == norm(inv) == norm(w[1:] + w[:1])
            count += 1
    print("proper associated subgroups", count, "base", old, "sharp lower", sharp)


@lru_cache(maxsize=90000)
def free_cost(w):
    if not w:
        return 0
    return min([1 + free_cost(w[1:])] +
               [free_cost(w[1:j]) + free_cost(w[j+1:])
                for j in range(1, len(w)) if w[0] == -w[j]])


def reduces_to_one(w):
    stack = []
    for x in w:
        if stack and stack[-1] == -x:
            stack.pop()
        else:
            stack.append(x)
    return not stack


def check_free():
    checks = rect = 0
    for w in words((1, -1, 2, -2), 6):
        k = next(k for k in range(len(w) + 1)
                 if any(reduces_to_one(x for i, x in enumerate(w) if i not in d)
                        for d in combinations(range(len(w)), k)))
        assert k == free_cost(w)
        checks += 1
    for m in range(10):
        for n in range(10):
            w = (1,)*m + (2,)*n + (-1,)*m + (-2,)*n
            assert free_cost(w) == 2 * min(m, n)
            rect += 1
    print("free deletion", checks, "rectangles", rect)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    check_semidirect()
    check_proper()
    check_free()
