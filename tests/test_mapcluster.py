import os
import random
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mapcluster_lab.core import (
    assign_costs,
    brute_optima,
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
    manhattan_distances,
    merge_family,
    min_regret_bruteforce,
    random_instance,
    shift_family,
    sigma_cost,
    violations_label,
    violations_map,
)


class TestExactOptima(unittest.TestCase):
    def test_oracle_matches_bruteforce(self):
        rng = random.Random(7)
        for _ in range(60):
            n = rng.randint(2, 6)
            k = rng.randint(1, min(3, n))
            pos, psi = random_instance(
                rng, n, k, 9, rng.choice(["voronoi", "random", "shift"]))
            D = line_distances(pos)
            for z in (1, 2, "inf"):
                self.assertEqual(exact_optima(D, psi, k, z),
                                 brute_optima(D, psi, k, z))

    def test_ordering_unconstrained_map_label(self):
        rng = random.Random(3)
        for _ in range(40):
            pos, psi = random_instance(rng, 9, 3, 20, "random")
            D = line_distances(pos)
            opt = exact_optima(D, psi, 3)
            for b in range(10):
                self.assertLessEqual(opt["U"], opt["M"][b])
                self.assertLessEqual(opt["M"][b], opt["L"][b])

    def test_budget_n_reaches_unconstrained(self):
        rng = random.Random(4)
        for _ in range(30):
            pos, psi = random_instance(rng, 8, 2, 20, "random")
            opt = exact_optima(line_distances(pos), psi, 2)
            self.assertEqual(opt["M"][8], opt["U"])
            self.assertEqual(opt["L"][8], opt["U"])

    def test_majority_budget_bound(self):
        # b >= n - sum_i ceil(|H_i|/k) always suffices for map to reach
        # the unconstrained optimum (majority mapping per cluster).
        from collections import Counter
        rng = random.Random(5)
        for _ in range(40):
            n, k = 11, 3
            pos, psi = random_instance(rng, n, k, 25, "random")
            opt = exact_optima(line_distances(pos), psi, k)
            sizes = Counter(psi).values()
            b = n - sum(-(-s // k) for s in sizes)
            self.assertEqual(opt["M"][b], opt["U"])

    def test_label_b0_is_hist(self):
        rng = random.Random(6)
        for _ in range(20):
            pos, psi = random_instance(rng, 8, 2, 20, "voronoi")
            D = line_distances(pos)
            opt = exact_optima(D, psi, 2)
            self.assertEqual(opt["L"][0], clustering_cost(D, psi))
            self.assertLessEqual(opt["M"][0], opt["L"][0])

    def test_shift_family(self):
        pos, psi, k = shift_family(1, 9, 10)
        opt = exact_optima(line_distances(pos), psi, k)
        self.assertEqual(opt["U"], 10)
        self.assertEqual(opt["M"][0], 10)   # f moves the single center
        self.assertEqual(opt["L"][0], 90)   # label cannot move it
        self.assertEqual(opt["L"][9], 90)
        self.assertEqual(opt["L"][10], 10)

    def test_interleaved_family(self):
        pos, psi, k = interleaved_family(3, 10)
        D = line_distances(pos)
        opt = exact_optima(D, psi, k)
        self.assertEqual(opt["U"], 0)
        self.assertEqual(opt["M"][:6], [50, 40, 30, 20, 10, 0])
        # split extension (future work in the paper) kills it at b=0
        self.assertEqual(exact_optima(D, psi, k, split=2)["M"][0], 0)

    def test_merge_family_label_flat_map_drops(self):
        pos, psi, k = merge_family(4, 10)
        opt = exact_optima(line_distances(pos), psi, k)
        self.assertEqual(opt["M"][:5], [40, 30, 20, 10, 0])
        self.assertEqual(opt["L"][:5], [40, 40, 40, 40, 40])

    def test_injective_never_beats_map(self):
        rng = random.Random(8)
        for _ in range(30):
            pos, psi = random_instance(rng, 9, 3, 20, "random")
            D = line_distances(pos)
            m = exact_optima(D, psi, 3)["M"]
            mi = exact_optima(D, psi, 3, injective=True)["M"]
            for b in range(10):
                self.assertLessEqual(m[b], mi[b])

    def test_split_never_worse_than_map(self):
        rng = random.Random(9)
        for _ in range(30):
            pos, psi = random_instance(rng, 9, 2, 20, "random")
            D = line_distances(pos)
            m = exact_optima(D, psi, 2)["M"]
            ms = exact_optima(D, psi, 2, split=2)["M"]
            for b in range(10):
                self.assertLessEqual(ms[b], m[b])

    def test_weighted_cost_unweighted_violations(self):
        # one heavy point: cost scales with weight, budget does not
        pos, psi, k = shift_family(1, 1, 10)
        D = line_distances(pos)
        opt = exact_optima(D, psi, k, weights=[1, 100])
        self.assertEqual(opt["U"], 10)
        self.assertEqual(opt["L"][0], 1000)
        self.assertEqual(opt["M"][0], 10)

    def test_manhattan(self):
        pts = [(0, 0), (0, 3), (4, 0), (4, 3)]
        D = manhattan_distances(pts)
        psi = (0, 0, 2, 2)
        opt = exact_optima(D, psi, 2)
        self.assertEqual(opt, brute_optima(D, psi, 2))

    def test_assign_costs_gain_trick(self):
        D = line_distances([0, 2, 9, 10])
        costs = assign_costs(D, (0, 3), [0, 0, 0, 0])
        self.assertEqual(costs[0], 0 + 2 + 9 + 10)
        self.assertEqual(costs[2], 0 + 2 + 1 + 0)
        self.assertEqual(costs[4], costs[2])

    def test_violations(self):
        psi = (0, 0, 2, 2)
        phi = (2, 2, 0, 0)
        self.assertEqual(violations_label(psi, phi), 4)
        self.assertEqual(violations_map(psi, phi), 0)  # f swaps centers


class TestForm(unittest.TestCase):
    def test_form_feasible_and_bound_exact_sigma(self):
        rng = random.Random(11)
        for _ in range(40):
            n, k = 10, 3
            pos, psi = random_instance(rng, n, k, 25, "shift")
            D = line_distances(pos)
            opt = exact_optima(D, psi, k)
            sigma = exact_unconstrained(D, k)[1]
            for b in (0, 1, 3, 5):
                r = form(D, psi, k, b, sigma)
                self.assertLessEqual(violations_map(psi, r["phi"]), b)
                self.assertLessEqual(len(set(r["phi"])), k)
                # Theorem 2 with beta = 1: cost <= 3 * OPT
                self.assertLessEqual(r["cost"], 3 * opt["M"][b])

    def test_form_bound_general_beta(self):
        rng = random.Random(12)
        for _ in range(30):
            n, k = 10, 2
            pos, psi = random_instance(rng, n, k, 25, "voronoi")
            D = line_distances(pos)
            opt = exact_optima(D, psi, k)
            sigma = greedy_farthest_sigma(D, k)
            if opt["U"] == 0:
                continue
            beta = Fraction(sigma_cost(D, sigma), opt["U"])
            for b in (0, 2, 4):
                r = form(D, psi, k, b, sigma)
                self.assertLessEqual(Fraction(r["cost"]),
                                     (beta + 2) * opt["M"][b])

    def test_lemma1_regret_minimal(self):
        rng = random.Random(13)
        for _ in range(40):
            n, k = 9, 3
            pos, psi = random_instance(rng, n, k, 20, "random")
            D = line_distances(pos)
            sigma = exact_unconstrained(D, k)[1]
            for b in (0, 2, 4):
                r = form(D, psi, k, b, sigma, hist_fallback=False)
                self.assertEqual(r["regret"],
                                 min_regret_bruteforce(D, psi, b, sigma))

    def test_raw_form_cost_equals_gmr(self):
        # Regrets are nonnegative, so minimizing over |S| >= n-b (FORM)
        # and |S| = n-b (GMR) give the same cost; FORM's only edge over
        # GMR as described is the HIST fallback.
        rng = random.Random(14)
        for _ in range(40):
            n, k = 9, 2
            pos, psi = random_instance(rng, n, k, 20, "shift")
            D = line_distances(pos)
            sigma = exact_unconstrained(D, k)[1]
            for b in (0, 1, 3):
                raw = form(D, psi, k, b, sigma, hist_fallback=False)
                self.assertEqual(raw["cost"], gmr(D, psi, k, b, sigma)["cost"])
                full = form(D, psi, k, b, sigma)
                self.assertLessEqual(full["cost"], raw["cost"])

    def test_hist_fallback_fires(self):
        # sigma far from historical structure: keeping psi wins
        pos = [0, 1, 2, 30, 31, 32]
        psi = (0, 0, 0, 3, 3, 3)
        D = line_distances(pos)
        r = form(D, psi, 2, 0, (2, 5))
        self.assertLessEqual(r["cost"], clustering_cost(D, psi))

    def test_form_b_n_is_sigma(self):
        rng = random.Random(15)
        for _ in range(20):
            n, k = 9, 2
            pos, psi = random_instance(rng, n, k, 20, "voronoi")
            D = line_distances(pos)
            sigma = exact_unconstrained(D, k)[1]
            r = form(D, psi, k, n, sigma, hist_fallback=False)
            self.assertEqual(r["cost"], sigma_cost(D, sigma))

    def test_form_z2_bound_analogue(self):
        # Theorem 4 at z=2, beta=1: factor 1.95 + 8.24 = 10.19
        rng = random.Random(16)
        for _ in range(30):
            n, k = 9, 2
            pos, psi = random_instance(rng, n, k, 20, "voronoi")
            D = line_distances(pos)
            opt = exact_optima(D, psi, k, z=2)
            sigma = exact_unconstrained(D, k, z=2)[1]
            for b in (0, 2):
                r = form(D, psi, k, b, sigma, z=2)
                self.assertLessEqual(Fraction(r["cost"]),
                                     Fraction(1019, 100) * opt["M"][b])

    def test_form_injective_not_better(self):
        rng = random.Random(17)
        for _ in range(30):
            n, k = 9, 3
            pos, psi = random_instance(rng, n, k, 20, "random")
            D = line_distances(pos)
            sigma = exact_unconstrained(D, k)[1]
            for b in (0, 2):
                a = form(D, psi, k, b, sigma, hist_fallback=False)
                c = form(D, psi, k, b, sigma, hist_fallback=False,
                         injective=True)
                self.assertLessEqual(a["cost"], c["cost"])


class TestSigmaSources(unittest.TestCase):
    def test_local_search_improves_greedy(self):
        rng = random.Random(18)
        for _ in range(30):
            pos, psi = random_instance(rng, 12, 3, 30, "voronoi")
            D = line_distances(pos)
            g = greedy_farthest_sigma(D, 3)
            loc = local_search_sigma(D, 3, g)
            self.assertEqual(len(loc), 3)
            self.assertLessEqual(sigma_cost(D, loc), sigma_cost(D, g))

    def test_kmedianpp_seeded(self):
        rng = random.Random(19)
        pos, psi = random_instance(rng, 12, 3, 30, "voronoi")
        D = line_distances(pos)
        a = kmedianpp_sigma(D, 3, random.Random(42))
        b = kmedianpp_sigma(D, 3, random.Random(42))
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 3)

    def test_exact_unconstrained(self):
        D = line_distances([0, 2, 3, 10, 12])
        cost, C = exact_unconstrained(D, 2)
        self.assertEqual(cost, 5)
        self.assertEqual(sigma_cost(D, C), 5)


class TestExhaustiveSmall(unittest.TestCase):
    def test_exhaustive_n5_reach_and_form_worst(self):
        # Full scan: positions multiset in 0..4, n=5, k=2 (10,080
        # instances).  Map always reaches U by b=2; FORM with exact
        # sigma never exceeds 2x OPT on this family.
        worst = Fraction(0)
        count = 0
        for pos, psi in exhaustive_line_instances(5, 5, 2):
            count += 1
            D = line_distances(pos)
            opt = exact_optima(D, psi, 2)
            self.assertEqual(opt["M"][2], opt["U"])
            sigma = exact_unconstrained(D, 2)[1]
            for b in range(6):
                if opt["M"][b] == 0:
                    continue
                r = form(D, psi, 2, b, sigma)
                ratio = Fraction(r["cost"], opt["M"][b])
                if ratio > worst:
                    worst = ratio
        self.assertEqual(count, 10080)
        self.assertEqual(worst, 2)

    def test_budget_to_reach(self):
        self.assertEqual(budget_to_reach([10, 7, 7, 3], 7), 1)
        self.assertIsNone(budget_to_reach([10, 7], 3))


if __name__ == "__main__":
    unittest.main()
