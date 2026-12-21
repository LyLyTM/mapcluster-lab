"""Exact small-scale laboratory for Map-Consistent k-Clustering.

Model (Gadekar, Gionis, Marette, Niessen, arXiv:2612.30729v1):
points X with a metric d, a historical k-clustering psi (assignment
function), a relabeling budget b.  A solution is a k-clustering phi
plus a center mapping f : C_psi -> X; it is feasible when
Delta_f(psi, phi) = |{x : f(psi(x)) != phi(x)}| <= b, and its cost is
cost_z(phi) = sum_x d(x, phi(x))^z (max for z = infinity).  The
label-consistent problem is the special case f = identity.

Everything here is exact (integers / Fractions) except the seeded
k-median++ sampler and the temporal-drift Monte Carlo, which say so.
Centers must be points of X, as in the paper.  Points may carry
weights (multiplicities) for the cost; violations always count
points, not weight, as in the paper.
"""

from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
import random

INF = float("inf")


# ---------------------------------------------------------------- distances

def line_distances(positions):
    """Distance matrix for points on a line at the given positions."""
    return [[abs(a - b) for b in positions] for a in positions]


def manhattan_distances(points):
    return [[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in points]
            for a in points]


def _weights(n, weights):
    if weights is None:
        return [1] * n
    out = []
    for w in weights:
        f = Fraction(w)
        out.append(f.numerator if f.denominator == 1 else f)
    return out


def _w_matrix(D, z):
    """Per-point assignment weights W[i][c] = d(i, c)^z (z finite)."""
    if z == "inf":
        return D
    return [[d ** z for d in row] for row in D]


def clustering_cost(D, phi, z=1, weights=None):
    n = len(D)
    w = _weights(n, weights)
    if z == "inf":
        return max(D[i][phi[i]] for i in range(n))
    return sum(w[i] * D[i][phi[i]] ** z for i in range(n))


def hist_clusters(psi):
    hist = sorted(set(psi))
    return hist, {h: [i for i in range(len(psi)) if psi[i] == h] for h in hist}


def violations_label(psi, phi):
    return sum(1 for a, b in zip(psi, phi) if a != b)


def violations_map(psi, phi):
    """min_f Delta_f(psi, phi): per historical cluster, map to the
    center that preserves the most points."""
    _, clusters = hist_clusters(psi)
    total = 0
    for idx in clusters.values():
        total += len(idx) - max(Counter(phi[i] for i in idx).values())
    return total


# ------------------------------------------------------- exact assignment DP

def _assign_costs_additive(W, C, target, weights):
    """For fixed centers C and per-point preserved target, the minimum
    additive cost with at most b violations, for every b = 0..n.

    Gain trick: start from preserving everybody (when the target is
    open); violating point i can save W[i][target] - min_{c != target}
    W[i][c], so violate the points with the largest positive gains.
    Points whose target is not open are forced violations.
    """
    n = len(W)
    Cset = set(C)
    base = 0
    gains = []
    forced = 0
    for i in range(n):
        if target[i] in Cset:
            a = W[i][target[i]]
            others = [W[i][c] for c in C if c != target[i]]
            base += weights[i] * a
            if others:
                gains.append(weights[i] * (a - min(others)))
        else:
            forced += 1
            base += weights[i] * min(W[i][c] for c in C)
    gains.sort(reverse=True)
    out = []
    saved = 0
    taken = 0
    for b in range(n + 1):
        if b < forced:
            out.append(None)
            continue
        while taken < min(b - forced, len(gains)) and gains[taken] > 0:
            saved += gains[taken]
            taken += 1
        out.append(base - saved)
    return out


def _assign_costs_inf(D, C, target):
    """k-center analogue: minimum radius with at most b violations."""
    n = len(D)
    dp = [INF] * (n + 1)
    dp[0] = 0
    for i in range(n):
        nd = [INF] * (n + 1)
        for v in range(n + 1):
            if dp[v] == INF:
                continue
            for c in C:
                nv = v + (c != target[i])
                val = max(dp[v], D[i][c])
                if val < nd[nv]:
                    nd[nv] = val
        dp = nd
    for b in range(1, n + 1):
        dp[b] = min(dp[b], dp[b - 1])
    return dp


def assign_costs(D, C, target, z=1, weights=None):
    n = len(D)
    w = _weights(n, weights)
    if z == "inf":
        return _assign_costs_inf(D, C, target)
    return _assign_costs_additive(_w_matrix(D, z), C, target, w)


# ------------------------------------------------------------ exact optima

def exact_unconstrained(D, k, z=1, weights=None):
    """Exact unconstrained (k, z)-clustering: (cost, centers)."""
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    best = None
    for C in combinations(range(n), min(k, n)):
        if z == "inf":
            cost = max(min(D[i][c] for c in C) for i in range(n))
        else:
            cost = sum(w[i] * min(W[i][c] for c in C) for i in range(n))
        if best is None or cost < best[0]:
            best = (cost, C)
    return best


def exact_optima(D, psi, k, z=1, weights=None, injective=False, split=1):
    """Exact OPT for unconstrained / map-consistent / label-consistent.

    Returns dict with 'U' (unconstrained cost), 'M' and 'L' lists where
    M[b] / L[b] is the optimal cost with at most b relabelings.
    Options: injective=True restricts f to be injective (no merging);
    split=s lets each historical center map to a set of up to s centers
    (a point is preserved when phi(x) lies in the set) -- an extension
    the paper leaves to future work.  split applies to 'M' only and
    requires finite z.

    Method: enumerate center sets C (|C| = k; padding with dummy
    centers never hurts), enumerate f, and solve the assignment with
    the gain trick.  Restricting f to land in C is without loss: an
    f-value outside C preserves nobody and can be moved into C without
    increasing violations.
    """
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    hist, clusters = hist_clusters(psi)
    bestU = None
    bestM = [None] * (n + 1)
    bestL = [None] * (n + 1)

    def upd(arr, vals):
        for b in range(n + 1):
            if vals[b] is not None and (arr[b] is None or vals[b] < arr[b]):
                arr[b] = vals[b]

    for C in combinations(range(n), min(k, n)):
        if z == "inf":
            u = max(min(D[i][c] for c in C) for i in range(n))
        else:
            u = sum(w[i] * min(W[i][c] for c in C) for i in range(n))
        if bestU is None or u < bestU:
            bestU = u
        upd(bestL, _assign_costs_inf(D, C, list(psi)) if z == 'inf' else _assign_costs_additive(W, C, list(psi), w))
        if split == 1:
            f_iter = (permutations(C, len(hist)) if injective
                      else product(C, repeat=len(hist)))
            for fvals in f_iter:
                f = dict(zip(hist, fvals))
                target = [f[psi[i]] for i in range(n)]
                upd(bestM, _assign_costs_inf(D, C, target) if z == 'inf' else _assign_costs_additive(W, C, target, w))
        else:
            if z == "inf":
                raise ValueError("split extension needs finite z")
            subsets = []
            for s in range(1, split + 1):
                subsets += list(combinations(C, s))
            # per cluster / subset: base cost and violation gains
            per_cluster = []
            for h in hist:
                options = []
                for A in subsets:
                    base = 0
                    gains = []
                    for i in clusters[h]:
                        a = min(W[i][c] for c in A)
                        others = [W[i][c] for c in C if c not in A]
                        base += w[i] * a
                        if others:
                            gains.append(w[i] * (a - min(others)))
                    options.append((base, gains))
                per_cluster.append(options)
            for choice in product(*[range(len(o)) for o in per_cluster]):
                base = sum(per_cluster[j][choice[j]][0] for j in range(len(hist)))
                gains = []
                for j in range(len(hist)):
                    gains += per_cluster[j][choice[j]][1]
                gains.sort(reverse=True)
                vals = []
                saved = 0
                taken = 0
                for b in range(n + 1):
                    while taken < min(b, len(gains)) and gains[taken] > 0:
                        saved += gains[taken]
                        taken += 1
                    vals.append(base - saved)
                upd(bestM, vals)
    return {"U": bestU, "M": bestM, "L": bestL}


def brute_optima(D, psi, k, z=1, weights=None):
    """Reference oracle: enumerate every assignment phi.  Small n only."""
    n = len(D)
    bestU = None
    bestM = [None] * (n + 1)
    bestL = [None] * (n + 1)
    for phi in product(range(n), repeat=n):
        if len(set(phi)) > k:
            continue
        c = clustering_cost(D, phi, z, weights)
        if bestU is None or c < bestU:
            bestU = c
        vm = violations_map(psi, phi)
        vl = violations_label(psi, phi)
        for b in range(vm, n + 1):
            if bestM[b] is None or c < bestM[b]:
                bestM[b] = c
        for b in range(vl, n + 1):
            if bestL[b] is None or c < bestL[b]:
                bestL[b] = c
    return {"U": bestU, "M": bestM, "L": bestL}


# ------------------------------------------------------------------- FORM

def _regret_profiles(D, psi, sigma, z, weights):
    """bestCost profiles of FORM: for each historical cluster and each
    m, the minimum total regret of preserving m points and the center
    attaining it (Algorithm 1, phase (i))."""
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    hist, clusters = hist_clusters(psi)
    nearest = {i: min(sigma, key=lambda c: (W[i][c], c)) for i in range(n)}
    profiles = []
    for h in hist:
        idx = clusters[h]
        prof = []
        for m in range(len(idx) + 1):
            best = None
            for c in sigma:
                regs = sorted((w[i] * (W[i][c] - W[i][nearest[i]]), i)
                              for i in idx)
                val = sum(r for r, _ in regs[:m])
                if best is None or val < best[0]:
                    best = (val, c, frozenset(i for _, i in regs[:m]))
            prof.append(best)
        profiles.append(prof)
    return hist, clusters, nearest, profiles


def solve_mckp(profiles, cluster_sizes, b):
    """Minimum-cost multiple-choice knapsack of FORM phase (ii):
    choose m_i preserved per cluster with sum (|H_i| - m_i) <= b.
    Returns (total regret, tuple of m_i)."""
    dp = {0: (0, ())}
    for hi, size in enumerate(cluster_sizes):
        nd = {}
        for used, (cost, choice) in dp.items():
            for m in range(size + 1):
                nu = used + size - m
                if nu > b:
                    continue
                val = cost + profiles[hi][m][0]
                if nu not in nd or val < nd[nu][0]:
                    nd[nu] = (val, choice + (m,))
        dp = nd
    return min(dp.values())


def form(D, psi, k, b, sigma, z=1, weights=None, hist_fallback=True,
         injective=False):
    """FindOptimalRegretMapping (Algorithm 1 of the paper), verbatim
    for z = 1.  For z = 2 the regret is d^2-based (the analogue behind
    Theorem 4); for z = 'inf' the regret is d-based, which is our own
    analogue, not the paper's k-center algorithm.

    sigma is the center set of an unconstrained solution.  Returns a
    dict with cost, phi, f, preserved set S, total regret, and whether
    the HIST fallback (keep psi when cheaper) fired.  injective=True
    restricts f to be injective by brute force over permutations
    (small k only), replacing the MCKP phase.
    """
    n = len(D)
    hist, clusters, nearest, profiles = _regret_profiles(
        D, psi, sigma, z, weights)
    if injective:
        w = _weights(n, weights)
        W = _w_matrix(D, z)
        best = None
        for fvals in permutations(sigma, len(hist)):
            f = dict(zip(hist, fvals))
            regs = sorted((w[i] * (W[i][f[psi[i]]] - W[i][nearest[i]]), i)
                          for i in range(n))
            regret = sum(r for r, _ in regs[:n - b])
            S = frozenset(i for _, i in regs[:n - b])
            if best is None or regret < best[0]:
                best = (regret, f, S)
        regret, f, S = best
    else:
        regret, choice = solve_mckp(
            profiles, [len(clusters[h]) for h in hist], b)
        f = {}
        S = set()
        for hi, h in enumerate(hist):
            _, c, s = profiles[hi][choice[hi]]
            f[h] = c
            S |= s
        S = frozenset(S)
    phi = tuple(f[psi[i]] if i in S else nearest[i] for i in range(n))
    cost = clustering_cost(D, phi, z, weights)
    hist_cost = clustering_cost(D, psi, z, weights)
    used_fallback = False
    if hist_fallback and hist_cost < cost:
        phi = tuple(psi)
        f = {h: h for h in hist}
        cost = hist_cost
        used_fallback = True
    return {"cost": cost, "phi": phi, "f": f, "S": S, "regret": regret,
            "hist_fallback": used_fallback, "hist_cost": hist_cost}


def gmr(D, psi, k, b, sigma, z=1, weights=None):
    """GuessMinimizeRegret (Section 4.1 warm-up): guess every mapping
    f : C_psi -> C_sigma, preserve the n-b smallest-regret points.
    No HIST fallback, as in the paper's description."""
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    hist, _ = hist_clusters(psi)
    nearest = {i: min(sigma, key=lambda c: (W[i][c], c)) for i in range(n)}
    best = None
    for fvals in product(sigma, repeat=len(hist)):
        f = dict(zip(hist, fvals))
        regs = sorted((w[i] * (W[i][f[psi[i]]] - W[i][nearest[i]]), i)
                      for i in range(n))
        S = frozenset(i for _, i in regs[:n - b])
        phi = tuple(f[psi[i]] if i in S else nearest[i] for i in range(n))
        cost = clustering_cost(D, phi, z, weights)
        if best is None or cost < best["cost"]:
            best = {"cost": cost, "phi": phi, "f": f, "S": S}
    return best


def min_regret_bruteforce(D, psi, b, sigma, z=1, weights=None):
    """Lemma 1 oracle: min over f : C_psi -> C_sigma and S, |S| >= n-b,
    of the total regret sum_{x in S} delta_sigma(x, f(psi(x)))."""
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    hist, _ = hist_clusters(psi)
    nearest = {i: min(sigma, key=lambda c: (W[i][c], c)) for i in range(n)}
    best = None
    for fvals in product(sigma, repeat=len(hist)):
        f = dict(zip(hist, fvals))
        regs = sorted(w[i] * (W[i][f[psi[i]]] - W[i][nearest[i]])
                      for i in range(n))
        # |S| >= n-b: take the n-b smallest, plus any further negatives
        # (regrets are >= 0 here since nearest minimizes, but keep the
        # general form for safety)
        val = sum(regs[:n - b]) + sum(r for r in regs[n - b:] if r < 0)
        if best is None or val < best:
            best = val
    return best


# ------------------------------------------------------------- sigma sources

def greedy_farthest_sigma(D, k, z=1, weights=None):
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    first = min(range(n), key=lambda i: sum(w[j] * W[j][i] for j in range(n)))
    C = [first]
    while len(C) < min(k, n):
        C.append(max((i for i in range(n) if i not in C),
                     key=lambda i: min(W[i][c] for c in C)))
    return tuple(sorted(C))


def local_search_sigma(D, k, C, z=1, weights=None):
    """Single-swap local search on the unconstrained objective."""
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)

    def cost(C):
        if z == "inf":
            return max(min(D[i][c] for c in C) for i in range(n))
        return sum(w[i] * min(W[i][c] for c in C) for i in range(n))

    C = tuple(sorted(C))
    improved = True
    while improved:
        improved = False
        for c in list(C):
            for i in range(n):
                if i in C:
                    continue
                C2 = tuple(sorted([x for x in C if x != c] + [i]))
                if cost(C2) < cost(C):
                    C = C2
                    improved = True
                    break
            if improved:
                break
    return C


def kmedianpp_sigma(D, k, rng, weights=None):
    """k-median++ seeding (D^2 sampling), seeded; returns centers.
    Float probabilities -- the only non-exact sigma source."""
    n = len(D)
    w = [float(x) for x in _weights(n, weights)]
    first = rng.randrange(n)
    C = [first]
    while len(C) < min(k, n):
        d2 = [min(D[i][c] for c in C) ** 2 * w[i] for i in range(n)]
        total = sum(d2)
        if total == 0:
            C.append(next(i for i in range(n) if i not in C))
            continue
        r = rng.random() * total
        acc = 0.0
        for i in range(n):
            acc += d2[i]
            if acc >= r and i not in C:
                C.append(i)
                break
        else:
            C.append(next(i for i in range(n) if i not in C))
    return tuple(sorted(C))


def sigma_cost(D, sigma, z=1, weights=None):
    n = len(D)
    w = _weights(n, weights)
    W = _w_matrix(D, z)
    if z == "inf":
        return max(min(D[i][c] for c in sigma) for i in range(n))
    return sum(w[i] * min(W[i][c] for c in sigma) for i in range(n))


# ---------------------------------------------------------- instance families

def shift_family(m_old, m_new, gap):
    """k = 1: m_old points at 0 (historical center among them) and the
    cluster has shifted: m_new points at gap.  Historical psi assigns
    everybody to a point at 0.  Map-consistent reaches the unconstrained
    optimum at b = 0 (f moves the single center); label-consistent
    cannot move it until b = n."""
    positions = [0] * m_old + [gap] * m_new
    psi = tuple([0] * (m_old + m_new))
    return positions, psi, 1


def interleaved_family(m, gap):
    """k = 2: each historical cluster has m points at 0 and m at gap;
    labels are perfectly interleaved with location."""
    positions = [0] * (2 * m) + [gap] * (2 * m)
    # historical centers: index 0 (at 0) and index 2m (at gap);
    # cluster of 0: m points at 0 + m points at gap; cluster of 2m: rest
    psi = []
    for i in range(4 * m):
        if i < m or (2 * m <= i < 3 * m):
            psi.append(0)
        else:
            psi.append(2 * m)
    psi[2 * m] = 2 * m
    return positions, tuple(psi), 2


def merge_family(m, gap):
    """k = 2 historical clusters both sitting on top of one new cluster:
    m points at 0 split between two historical centers, m points at
    gap in one of them.  Merging f beats injective f."""
    positions = [0] * (2 * m) + [gap] * m
    psi = []
    for i in range(3 * m):
        psi.append(0 if i < m else 2 * m - 1)
    psi[2 * m - 1] = 2 * m - 1
    return positions, tuple(psi), 2


def random_instance(rng, n, k, spread=30, mode="voronoi", shift=8):
    """Random line instance.  mode: how psi is built from historical
    centers -- 'voronoi' (nearest), 'random' (uniform label),
    'shift' (nearest after shifting point positions by +shift, i.e.
    the data drifted away from the historical centers)."""
    positions = sorted(rng.randint(0, spread) for _ in range(n))
    centers = rng.sample(range(n), k)
    psi = [None] * n
    for c in centers:
        psi[c] = c
    for i in range(n):
        if psi[i] is None:
            if mode == "voronoi":
                psi[i] = min(centers, key=lambda c: (abs(positions[i] - positions[c]), c))
            elif mode == "random":
                psi[i] = rng.choice(centers)
            elif mode == "shift":
                psi[i] = min(centers, key=lambda c: (abs(positions[i] + shift - positions[c]), c))
            else:
                raise ValueError(mode)
    return positions, tuple(psi)


def exhaustive_line_instances(npos, n, k):
    """All multisets of n positions in {0..npos-1} and all historical
    clusterings with k centers (each center assigned to itself)."""
    for pos in combinations_with_replacement(range(npos), n):
        for centers in combinations(range(n), k):
            others = [i for i in range(n) if i not in centers]
            for assign in product(centers, repeat=len(others)):
                psi = [None] * n
                for c in centers:
                    psi[c] = c
                for i, a in zip(others, assign):
                    psi[i] = a
                yield pos, tuple(psi)


def budget_to_reach(costs_by_b, target):
    """Smallest b with costs_by_b[b] <= target (None if never)."""
    for b, c in enumerate(costs_by_b):
        if c is not None and c <= target:
            return b
    return None
