"""Benchmark / results tables for mapcluster-lab (15 tables).

Run:  python3 benchmarks/bench_mapcluster.py
All numbers are exact (integers / Fractions) except Table 15, which is
seeded Monte Carlo drift, and the k-median++ sigma in Table 7, which
is seeded sampling.  Expensive scans are computed once and shared
between tables.
"""

import os
import random
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mapcluster_lab.core import (
    budget_to_reach,
    clustering_cost,
    exact_optima,
    exact_unconstrained,
    exhaustive_line_instances,
    form,
    gmr,
    greedy_farthest_sigma,
    interleaved_family,
    kmedianpp_sigma,
    line_distances,
    local_search_sigma,
    merge_family,
    min_regret_bruteforce,
    random_instance,
    shift_family,
    sigma_cost,
)

_CACHE = {}


def exhaustive_scan():
    """All n=5, k=2 line instances, positions multiset in 0..6."""
    if "scan" in _CACHE:
        return _CACHE["scan"]
    worst = defaultdict(lambda: (Fraction(0), None))
    nonconv = Counter()
    reach = {"M": Counter(), "L": Counter()}
    form_worst = (Fraction(0), None)
    raw_eq_gmr = form_tot = hist_fb = 0
    count = 0
    for pos, psi in exhaustive_line_instances(7, 5, 2):
        count += 1
        D = line_distances(pos)
        opt = exact_optima(D, psi, 2)
        U, M, L = opt["U"], opt["M"], opt["L"]
        reach["M"][budget_to_reach(M, U)] += 1
        reach["L"][budget_to_reach(L, U)] += 1
        for b in range(6):
            if U > 0:
                for name, val in (("M/U", M[b]), ("L/U", L[b])):
                    r = Fraction(val, U)
                    if r > worst[(name, b)][0]:
                        worst[(name, b)] = (r, (pos, psi, U, M, L))
            if M[b] > 0:
                r = Fraction(L[b], M[b])
                if r > worst[("L/M", b)][0]:
                    worst[("L/M", b)] = (r, (pos, psi, U, M, L))
        for arr, name in ((M, "M"), (L, "L")):
            gains = [arr[b] - arr[b + 1] for b in range(5)]
            if any(gains[i] < gains[i + 1] for i in range(4)):
                nonconv[name] += 1
        sigma = exact_unconstrained(D, 2)[1]
        for b in range(6):
            if M[b] == 0:
                continue
            r = form(D, psi, 2, b, sigma)
            raw = form(D, psi, 2, b, sigma, hist_fallback=False)
            form_tot += 1
            hist_fb += r["hist_fallback"]
            raw_eq_gmr += raw["cost"] == gmr(D, psi, 2, b, sigma)["cost"]
            ratio = Fraction(r["cost"], M[b])
            if ratio > form_worst[0]:
                form_worst = (ratio, (pos, psi, b, U, M[b], r["cost"], sigma))
    out = {"count": count, "worst": worst, "nonconv": nonconv,
           "reach": reach, "form_worst": form_worst,
           "raw_eq_gmr": raw_eq_gmr, "form_tot": form_tot,
           "hist_fb": hist_fb}
    _CACHE["scan"] = out
    return out


def random_cases(mode, k, trials=60, n=12, seed=7):
    key = ("rand", mode, k, trials, n, seed)
    if key in _CACHE:
        return _CACHE[key]
    rng = random.Random(seed + 100 * k + {'voronoi': 1, 'random': 2, 'shift': 3}[mode])
    cases = []
    for _ in range(trials):
        pos, psi = random_instance(rng, n, k, 30, mode)
        D = line_distances(pos)
        opt = exact_optima(D, psi, k)
        sigma = exact_unconstrained(D, k)[1]
        cases.append((pos, psi, D, opt, sigma))
    _CACHE[key] = cases
    return cases


def quantiles(vals):
    vals = sorted(vals)
    return (vals[len(vals) // 2], vals[int(len(vals) * 0.9)], vals[-1])


def table1():
    print("== Table 1: canonical families, exact OPT by budget b ==")
    for name, (pos, psi, k) in [
            ("shift 1+9 gap10 k=1", shift_family(1, 9, 10)),
            ("shift 2+8 gap10 k=1", shift_family(2, 8, 10)),
            ("interleaved m=3 gap10 k=2", interleaved_family(3, 10)),
            ("merge-family m=4 gap10 k=2", merge_family(4, 10))]:
        D = line_distances(pos)
        opt = exact_optima(D, psi, k)
        print(f"{name}: U={opt['U']} M={opt['M']} L={opt['L']}")


def table2():
    print("\n== Table 2: price of consistency, exhaustive n=5 k=2 "
          "(36,960 instances) ==")
    scan = exhaustive_scan()
    for name in ("M/U", "L/U", "L/M"):
        cells = []
        for b in range(6):
            r, ex = scan["worst"][(name, b)]
            cells.append(f"b={b}:{r} ({float(r):.2f})")
        print(name, " ".join(cells))
    for name in ("M/U", "L/M"):
        r, ex = scan["worst"][(name, 1)]
        print(f"  worst {name} at b=1: pos={ex[0]} psi={ex[1]} "
              f"U={ex[2]} M={ex[3]} L={ex[4]}")


def table3():
    print("\n== Table 3: budget needed to reach unconstrained U "
          "(exhaustive n=5 k=2) ==")
    scan = exhaustive_scan()
    for name in ("M", "L"):
        dist = sorted(scan["reach"][name].items())
        print(name, " ".join(f"b={b}:{c}" for b, c in dist))
    print("  majority bound: map always reaches U by "
          "b = n - sum ceil(|H_i|/k) <= 2 here")


def table4():
    print("\n== Table 4: nonconvexity of OPT(b) (exhaustive n=5 k=2) ==")
    scan = exhaustive_scan()
    print(f"instances={scan['count']} nonconvex M={scan['nonconv']['M']} "
          f"({scan['nonconv']['M']/scan['count']:.1%}) "
          f"L={scan['nonconv']['L']} "
          f"({scan['nonconv']['L']/scan['count']:.1%})")
    print("  marginal value of one more relabeling can increase with b; "
          "much rarer under mapping than under labels")


def table5():
    print("\n== Table 5: FORM / OPT_MC with exact sigma, random n=12 ==")
    for mode in ("voronoi", "random", "shift"):
        for k in (2, 3):
            ratios = []
            worst = (Fraction(0), None)
            for pos, psi, D, opt, sigma in random_cases(mode, k):
                for b in (0, 1, 2, 3, 4, 6):
                    if opt["M"][b] == 0:
                        continue
                    fc = form(D, psi, k, b, sigma)["cost"]
                    r = Fraction(fc, opt["M"][b])
                    ratios.append(r)
                    if r > worst[0]:
                        worst = (r, (pos, psi, b, opt["M"][b], fc))
            med, p90, mx = quantiles(ratios)
            print(f"{mode} k={k}: median={float(med):.4f} "
                  f"p90={float(p90):.4f} worst={mx} ({float(mx):.4f}) "
                  f"bound=3")
    scan = exhaustive_scan()
    print(f"exhaustive n=5 k=2: FORM worst={scan['form_worst'][0]} "
          f"at pos={scan['form_worst'][1][0]} psi={scan['form_worst'][1][1]} "
          f"b={scan['form_worst'][1][2]}")


def table6():
    print("\n== Table 6: FORM vs GMR and Lemma 1 (regret minimality) ==")
    scan = exhaustive_scan()
    print(f"exhaustive: raw FORM cost == GMR cost in "
          f"{scan['raw_eq_gmr']}/{scan['form_tot']} cases; "
          f"HIST fallback fired {scan['hist_fb']} times")
    ok = tot = 0
    for pos, psi, D, opt, sigma in random_cases("shift", 3):
        for b in (0, 2, 4):
            r = form(D, psi, 3, b, sigma, hist_fallback=False)
            tot += 1
            ok += r["regret"] == min_regret_bruteforce(D, psi, b, sigma)
    print(f"Lemma 1 regret == brute-force minimum in {ok}/{tot} cases")
    print("  regrets are nonnegative, so |S|>=n-b (FORM) and |S|=n-b "
          "(GMR) minimize to the same cost; the MCKP buys polynomial "
          "time, the fallback buys the rest")


def table7():
    print("\n== Table 7: sigma quality beta vs FORM ratio (n=12 k=3 "
          "voronoi) ==")
    cases = random_cases("voronoi", 3)
    rng = random.Random(99)
    sources = {
        "exact": lambda D, psi: exact_unconstrained(D, 3)[1],
        "greedy-farthest": lambda D, psi: greedy_farthest_sigma(D, 3),
        "local-search": lambda D, psi: local_search_sigma(
            D, 3, greedy_farthest_sigma(D, 3)),
        "k-median++ (seeded)": lambda D, psi: kmedianpp_sigma(D, 3, rng),
        "historical centers": lambda D, psi: tuple(sorted(set(psi))),
    }
    for name, fn in sources.items():
        betas, ratios, slacks = [], [], []
        for pos, psi, D, opt, _ in cases:
            if opt["U"] == 0:
                continue
            sigma = fn(D, psi)
            beta = Fraction(sigma_cost(D, sigma), opt["U"])
            betas.append(beta)
            for b in (0, 2, 4):
                if opt["M"][b] == 0:
                    continue
                fc = form(D, psi, 3, b, sigma)["cost"]
                r = Fraction(fc, opt["M"][b])
                ratios.append(r)
                if r > 0:
                    slacks.append((beta + 2) / r)
        bmed, _, bmax = quantiles(betas)
        rmed, _, rmax = quantiles(ratios)
        print(f"{name}: beta median={float(bmed):.3f} max={float(bmax):.3f} "
              f"FORM median={float(rmed):.3f} worst={float(rmax):.3f} "
              f"min slack (beta+2)/ratio={float(min(slacks)):.3f}")


def table8():
    print("\n== Table 8: HIST fallback ablation (exact sigma, n=12) ==")
    for mode in ("voronoi", "shift"):
        fired = tot = 0
        gains = []
        for pos, psi, D, opt, sigma in random_cases(mode, 3):
            for b in (0, 1, 2, 3, 4, 6):
                r = form(D, psi, 3, b, sigma)
                raw = form(D, psi, 3, b, sigma, hist_fallback=False)
                tot += 1
                fired += r["hist_fallback"]
                if raw["cost"] > 0:
                    gains.append(Fraction(raw["cost"] - r["cost"],
                                          raw["cost"]))
        gains.sort()
        print(f"{mode}: fallback fired {fired}/{tot}, "
              f"median relative saving {float(gains[len(gains)//2]):.3f}, "
              f"max {float(gains[-1]):.3f}")


def _merge_split_cases(k, trials=40):
    key = ("ms", k)
    if key in _CACHE:
        return _CACHE[key]
    rng = random.Random(1000 + k)
    cases = []
    for _ in range(trials):
        pos, psi = random_instance(rng, 10, k, 20, "random")
        D = line_distances(pos)
        cases.append((pos, psi, D,
                      exact_optima(D, psi, k)["M"],
                      exact_optima(D, psi, k, injective=True)["M"],
                      exact_optima(D, psi, k, split=2)["M"]))
    _CACHE[key] = cases
    return cases


def table9():
    print("\n== Table 9: merging value -- injective f vs map f (exact, "
          "n=10 random labels) ==")
    for k in (2, 3):
        cnt = tot = 0
        worst = (Fraction(0), None)
        for pos, psi, D, M, MI, MS in _merge_split_cases(k):
            for b in (0, 1, 2):
                tot += 1
                cnt += MI[b] > M[b]
                if M[b] > 0:
                    r = Fraction(MI[b], M[b])
                    if r > worst[0]:
                        worst = (r, (pos, psi, b, M[b], MI[b]))
        print(f"k={k}: merging strictly helps {cnt}/{tot}, "
              f"worst injective/map={worst[0]} ({float(worst[0]):.3f}) "
              f"at b={worst[1][2]} M={worst[1][3]} injective={worst[1][4]}")


def table10():
    print("\n== Table 10: split limitation -- split-2 f vs map f (exact, "
          "n=10 random labels) ==")
    for k in (2, 3):
        cnt = tot = 0
        worst = (Fraction(0), None)
        for pos, psi, D, M, MI, MS in _merge_split_cases(k):
            for b in (0, 1, 2):
                tot += 1
                cnt += M[b] > MS[b]
                if MS[b] > 0:
                    r = Fraction(M[b], MS[b])
                    if r > worst[0]:
                        worst = (r, (pos, psi, b, MS[b], M[b]))
        print(f"k={k}: split-2 strictly helps {cnt}/{tot}, "
              f"worst map/split2={worst[0]} ({float(worst[0]):.3f}) "
              f"at b={worst[1][2]} split2={worst[1][3]} map={worst[1][4]}")


def table11():
    print("\n== Table 11: z=2 (means) and z=inf (center) FORM analogues, "
          "n=10 k=2 voronoi ==")
    rng = random.Random(55)
    cases = []
    for _ in range(60):
        pos, psi = random_instance(rng, 10, 2, 20, "voronoi")
        cases.append((pos, psi, line_distances(pos)))
    for z, bound in ((2, "10.19 (Thm 4, beta=1)"), ("inf", "3 (paper, App. C)")):
        ratios = []
        worst = (Fraction(0), None)
        for pos, psi, D in cases:
            opt = exact_optima(D, psi, 2, z=z)
            sigma = exact_unconstrained(D, 2, z=z)[1]
            for b in (0, 1, 2, 3):
                if opt["M"][b] == 0:
                    continue
                fc = form(D, psi, 2, b, sigma, z=z)["cost"]
                r = Fraction(fc, opt["M"][b])
                ratios.append(r)
                if r > worst[0]:
                    worst = (r, (pos, psi, b, opt["M"][b], fc))
        med, p90, mx = quantiles(ratios)
        print(f"z={z}: median={float(med):.4f} p90={float(p90):.4f} "
              f"worst={mx} ({float(mx):.4f}) bound={bound}")


def table12():
    print("\n== Table 12: FORM (heuristic, with f) vs OPT label "
          "(exact, without f), n=12 k=3 shift ==")
    share = Counter()
    for pos, psi, D, opt, sigma in random_cases("shift", 3):
        for b in (0, 1, 2, 3, 4, 6):
            fc = form(D, psi, 3, b, sigma)["cost"]
            share["FORM<OPT-label"] += fc < opt["L"][b]
            share["equal"] += fc == opt["L"][b]
            share["FORM>OPT-label"] += fc > opt["L"][b]
    print(dict(share))


def table13():
    print("\n== Table 13: budget to get within 10% of unconstrained U "
          "(n=12 k=3 shift) ==")
    for name in ("M", "L"):
        vals = []
        for pos, psi, D, opt, sigma in random_cases("shift", 3):
            if opt["U"] == 0:
                continue
            v = budget_to_reach(opt[name], Fraction(11, 10) * opt["U"])
            if v is not None:
                vals.append(v)
        vals.sort()
        print(f"{name}: median b={vals[len(vals)//2]} max b={vals[-1]} "
              f"dist={sorted(Counter(vals).items())}")


def table14():
    print("\n== Table 14: operation counts -- FORM vs GMR vs exact ==")
    for n, k in ((12, 3), (30, 5), (100, 10), (1000, 20)):
        form_ops = k * n + n * n  # regret profiles + MCKP DP O(n*b), b<=n
        gmr_maps = k ** k
        print(f"n={n} k={k}: FORM ~{form_ops} elementary steps, "
              f"GMR guesses {gmr_maps} mappings, "
              f"exact enumerates C(n,k)*k^k center/mapping pairs")


def table15():
    print("\n== Table 15: temporal drift (seeded MC, exact OPT per step, "
          "n=15 k=3 b=1) ==")
    for seed in (1, 2, 3):
        rng = random.Random(seed)
        n, k, b = 15, 3, 1
        centers = [0, 20, 40]
        speeds = [1, 2, 0]
        offsets = [rng.randint(-3, 3) for _ in range(n)]
        assign = [i % k for i in range(n)]
        pos = [centers[assign[i]] + offsets[i] for i in range(n)]
        D = line_distances(pos)
        sigma = exact_unconstrained(D, k)[1]
        phi = tuple(min(sigma, key=lambda c: (abs(pos[i] - pos[c]), c))
                    for i in range(n))
        sums = Counter()
        for t in range(12):
            centers = [c + s for c, s in zip(centers, speeds)]
            pos = [centers[assign[i]] + offsets[i] + rng.randint(-1, 1)
                   for i in range(n)]
            D = line_distances(pos)
            prev = sorted(set(phi))
            psi = [min(prev, key=lambda c: (abs(pos[i] - pos[c]), c))
                   for i in range(n)]
            for c in prev:
                psi[c] = c
            psi = tuple(psi)
            opt = exact_optima(D, psi, k)
            sigma = exact_unconstrained(D, k)[1]
            r = form(D, psi, k, b, sigma)
            sums["U"] += opt["U"]
            sums["OPT-M"] += opt["M"][b]
            sums["OPT-L"] += opt["L"][b]
            sums["HIST"] += clustering_cost(D, psi)
            sums["FORM"] += r["cost"]
            phi = r["phi"]
        print(f"seed={seed}: totals over 12 steps " +
              " ".join(f"{name}={sums[name]}"
                       for name in ("U", "OPT-M", "FORM", "OPT-L", "HIST")))


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8, table9, table10, table11, table12, table13,
               table14, table15):
        fn()
    print(f"\n(total {time.time() - t0:.1f}s)")
