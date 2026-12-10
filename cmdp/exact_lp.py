"""
Exact solution of the per-zone CMDP on the synthetic network.

Under the independence assumption every zone of a category is the same small
CMDP: 101 inventory levels, two periods and at most 13 actions. This script

1. builds that model from the scenario (hourly Skellam demand, 12 hours per
   period, the same reward and failure count as CMDPEnv),
2. solves it exactly as a linear program over stationary state-action
   distributions, for every category and r_max,
3. evaluates the learned greedy policies exactly in the same model.

It gives the optimal cost, the lowest failure rate any policy can reach, and
the gap between the learned policies and the optimum, without simulation.
The simulator's hourly correction, which makes the demand of all stations sum
to zero, enters through its effect on the demand of a single station.

Usage:
    uv run cmdp/exact_lp.py --categories 5
    uv run cmdp/exact_lp.py --categories 5 --failure-cost-coef 1.0 --seeds 100 110

Output (saved to results/cat{M}/exact/):
    exact_{bf}.csv   one row per r_max and category
    exact_{bf}.npz   the same numbers as arrays, per seed for the learned policies
"""

import argparse
import csv
import os
import pickle

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from scipy.stats import binom, skellam

from cmdp.config import R_MAX_VALUES, fmt_token
from common.av_actions import CAPACITY, available_actions
from common.config import GAMMA, get_scenario

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSI = 0.3  # fleet-penalty weight, as in CMDPEnv
HOURS = 12
N = CAPACITY + 1  # inventory levels 0..CAPACITY


def correction_pmf(demand_params, node_list, period, width=20):
    """Distribution of the hourly zero-sum correction one station receives.

    generate_global_demand moves single vehicles at random stations until the
    hourly demand of all stations sums to zero. With total demand s, a station
    gets Binomial(|s|, 1 / stations) corrections of the opposite sign.
    Returns the probabilities of corrections -width..width.
    """
    total_a = sum(
        n * rates[period][0] for n, rates in zip(node_list, demand_params, strict=True)
    )
    total_d = sum(
        n * rates[period][1] for n, rates in zip(node_list, demand_params, strict=True)
    )
    reach = int(10 * np.sqrt(total_a + total_d)) + 10
    totals = np.arange(-reach, reach + 1)
    weights = skellam.pmf(totals, total_a, total_d)
    pmf = np.zeros(2 * width + 1)
    for total, weight in zip(totals, weights, strict=True):
        counts = np.arange(width + 1)
        signed = width - np.sign(total) * counts
        np.add.at(
            pmf, signed, weight * binom.pmf(counts, abs(total), 1 / sum(node_list))
        )
    return pmf


def period_model(lambda_a, lambda_d, correction):
    """Twelve-hour transition matrix and expected failures for one period.

    Returns:
        P: P[m, n] = probability of ending the period with n vehicles when it
           starts with m vehicles after rebalancing.
        F: F[m] = expected number of failures over the period.
    """
    reach = 3 * CAPACITY
    pmf = skellam.pmf(np.arange(-reach, reach + 1), lambda_a, lambda_d)
    # Net hourly demand = Skellam demand + zero-sum correction
    pmf = np.convolve(pmf, correction)
    reach += len(correction) // 2
    support = np.arange(-reach, reach + 1)
    hour = np.zeros((N, N))
    hour_failures = np.zeros(N)
    for m in range(N):
        after = m + support
        np.add.at(hour[m], np.clip(after, 0, CAPACITY), pmf)
        hour_failures[m] = np.sum(pmf * np.maximum(-after, 0))

    P = np.eye(N)
    F = np.zeros(N)
    for _ in range(HOURS):
        F += P @ hour_failures
        P = P @ hour
    return P, F


class ZoneModel:
    """The CMDP of one zone of a category.

    A decision is taken at the start of period p (0 = morning, 1 = evening)
    with n vehicles in the zone. Decisions are indexed as (p, n, action).
    """

    def __init__(self, demand_params, params, failure_cost_coef, corrections):
        self.P, self.F = zip(
            *(
                period_model(lambda_a, lambda_d, correction)
                for (lambda_a, lambda_d), correction in zip(
                    demand_params, corrections, strict=True
                )
            ),
            strict=True,
        )
        self.departures = [HOURS * lambda_d for _, lambda_d in demand_params]
        # CMDPEnv uses the evening target for the morning action and vice versa
        targets = [
            (params["evening_target"], params["evening_threshold"]),
            (params["morning_target"], params["morning_threshold"]),
        ]
        self.decisions = [
            (p, n, a)
            for p in (0, 1)
            # The agent's state holds the period that just ended, 1 - p
            for n in range(N)
            for a in available_actions((n, 1 - p))
        ]
        self.failures = np.array([self.F[p][n + a] for p, n, a in self.decisions])
        self.rebalances = np.array([float(a != 0) for _, _, a in self.decisions])
        self.inventory = np.array([float(n) for _, n, _ in self.decisions])
        self.is_period = [
            np.array([float(p == q) for p, _, _ in self.decisions]) for q in (0, 1)
        ]
        excess = np.array(
            [
                max(0.0, abs(n + a - targets[p][0]) - targets[p][1])
                for p, n, a in self.decisions
            ]
        )
        self.reward = (
            -GAMMA * params["phi"] * self.rebalances
            - CSI * excess
            - failure_cost_coef * self.failures
        )

        # Stationarity: what flows into each state (p, n) equals what leaves it
        rows, cols, vals = [], [], []
        for j, (p, n, a) in enumerate(self.decisions):
            rows.append(p * N + n)
            cols.append(j)
            vals.append(1.0)
            probabilities = self.P[p][n + a]
            for n_next in np.nonzero(probabilities > 1e-12)[0]:
                rows.append((1 - p) * N + n_next)
                cols.append(j)
                vals.append(-probabilities[n_next])
        balance = coo_matrix((vals, (rows, cols)), shape=(2 * N, len(self.decisions)))
        # Last row: the distribution sums to one
        self.A_eq = vstack(
            [balance, csr_matrix(np.ones((1, len(self.decisions))))]
        ).tocsr()
        self.b_eq = np.append(np.zeros(2 * N), 1.0)

    def summarize(self, x):
        """Long-run averages of a stationary distribution x over decisions."""
        return {
            # Each period is half of the decisions, hence the factor 2
            "failure_rate_pct": [
                2
                * np.sum(x * self.failures * self.is_period[p])
                / self.departures[p]
                * 100
                for p in (0, 1)
            ],
            "base_return_per_day": 2 * np.sum(x * self.reward),
            "rebalances_per_day": 2 * np.sum(x * self.rebalances),
            # Vehicles in the zone at the start of the day, before rebalancing
            "inventory": 2 * np.sum(x * self.inventory * self.is_period[0]),
        }

    def solve(self, failure_bounds=None):
        """Best stationary policy with per-period failures within failure_bounds."""
        A_ub = b_ub = None
        if failure_bounds is not None:
            A_ub = np.array([self.failures * self.is_period[p] for p in (0, 1)])
            b_ub = np.asarray(failure_bounds) / 2
        result = linprog(
            -self.reward,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            bounds=(0, None),
            method="highs",
        )
        return self.summarize(result.x) if result.status == 0 else None

    def lowest_failure_rate(self):
        """Smallest worst-period failure rate (%) any stationary policy reaches."""
        rate = np.array(
            [
                2 * self.failures * self.is_period[p] / self.departures[p] * 100
                for p in (0, 1)
            ]
        )
        # Extra variable t with rate_p(x) <= t; minimize t
        result = linprog(
            np.append(np.zeros(len(self.decisions)), 1.0),
            A_ub=np.hstack([rate, -np.ones((2, 1))]),
            b_ub=np.zeros(2),
            A_eq=hstack([self.A_eq, csr_matrix((2 * N + 1, 1))]).tocsr(),
            b_eq=self.b_eq,
            bounds=(0, None),
            method="highs",
        )
        return result.x[-1]

    def evaluate(self, q_table):
        """Long-run averages of the greedy policy of a learned Q-table."""
        step = []  # step[p][n] = distribution of the next inventory
        chosen = {}
        for p in (0, 1):
            rows = np.zeros((N, N))
            for n in range(N):
                actions = available_actions((n, 1 - p))
                q_values = [q_table.get(((n, 1 - p), a), 0) for a in actions]
                action = actions[int(np.argmax(q_values))]
                chosen[(p, n)] = action
                rows[n] = self.P[p][n + action]
            step.append(rows)

        # Morning distribution after many days, starting like the simulator
        # with an empty zone
        morning = np.linalg.matrix_power(step[0] @ step[1], 2**14)[0]
        evening = morning @ step[0]
        x = np.array(
            [
                0.5 * (morning, evening)[p][n] * (chosen[(p, n)] == a)
                for p, n, a in self.decisions
            ]
        )
        return self.summarize(x)


def mean(values):
    """Mean over seeds, ignoring missing ones (nan if all are missing)."""
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if np.any(~np.isnan(values)) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", required=True, type=int, choices=[2, 3, 4, 5])
    parser.add_argument("--r-max-values", nargs="+", type=float, default=R_MAX_VALUES)
    parser.add_argument("--failure-cost-coef", type=float, default=0.0)
    parser.add_argument(
        "--seeds",
        nargs=2,
        type=int,
        default=[100, 110],
        help="Seed range [start, end) of the learned policies to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        default=SCRIPT_DIR,
        type=str,
        help="Directory the policies were trained into (training's --output-dir)",
    )
    args = parser.parse_args()

    scenario = get_scenario(args.categories)
    active_cats = scenario["active_cats"]
    bf_token = f"bf{fmt_token(args.failure_cost_coef)}"
    cat_dirname = f"cat{args.categories}"
    seeds = list(range(args.seeds[0], args.seeds[1]))
    metrics = ("base_return_per_day", "rebalances_per_day", "inventory")

    corrections = [
        correction_pmf(scenario["demand_params"], scenario["node_list"], period)
        for period in (0, 1)
    ]
    models = {
        cat: ZoneModel(
            scenario["demand_params"][cat_idx],
            scenario["station_params"][cat],
            args.failure_cost_coef,
            corrections,
        )
        for cat_idx, cat in enumerate(active_cats)
    }
    lowest = {cat: model.lowest_failure_rate() for cat, model in models.items()}

    # optimal: best policy within the r_max bound
    # learned: greedy policy of each trained Q-table
    # matched: best policy within the failure rates the learned policy reaches
    shape = (len(args.r_max_values), len(active_cats))
    arrays = {}
    for who, per_seed in (("optimal", ()), ("learned", (len(seeds),))):
        for name in metrics:
            arrays[f"{who}_{name}"] = np.full(shape + per_seed, np.nan)
        arrays[f"{who}_failure_rate_pct"] = np.full(shape + per_seed + (2,), np.nan)
    arrays["matched_base_return_per_day"] = np.full(shape + (len(seeds),), np.nan)
    rows = []
    for r_idx, r_max in enumerate(args.r_max_values):
        r_token = f"r{fmt_token(r_max)}"
        for cat_idx, cat in enumerate(active_cats):
            model = models[cat]
            bounds = [r_max * departures for departures in model.departures]
            optimal = model.solve(bounds)
            row = {
                "r_max": r_max,
                "category": cat,
                "lowest_reachable_failure_rate_pct": lowest[cat],
                "feasible": optimal is not None,
            }
            if optimal is not None:
                for name, value in optimal.items():
                    arrays[f"optimal_{name}"][r_idx, cat_idx] = value

            for seed_idx, seed in enumerate(seeds):
                path = os.path.join(
                    args.output_dir,
                    "q_tables",
                    cat_dirname,
                    f"seed{seed}",
                    f"q_table_{r_token}_{bf_token}_cat{cat}.pkl",
                )
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as file:
                    learned = model.evaluate(pickle.load(file))
                # Optimum for the service the learned policy actually delivers
                matched = model.solve(
                    np.array(learned["failure_rate_pct"])
                    / 100
                    * np.array(model.departures)
                    + 1e-9
                )
                for name, value in learned.items():
                    arrays[f"learned_{name}"][r_idx, cat_idx, seed_idx] = value
                if matched is not None:
                    arrays["matched_base_return_per_day"][r_idx, cat_idx, seed_idx] = (
                        matched["base_return_per_day"]
                    )

            for who in ("optimal", "learned"):
                for name in metrics:
                    row[f"{who}_{name}"] = mean(arrays[f"{who}_{name}"][r_idx, cat_idx])
                for p, period in enumerate(("morning", "evening")):
                    row[f"{who}_failure_rate_pct_{period}"] = mean(
                        arrays[f"{who}_failure_rate_pct"][r_idx, cat_idx, ..., p]
                    )
            row["matched_base_return_per_day"] = mean(
                arrays["matched_base_return_per_day"][r_idx, cat_idx]
            )
            rows.append(row)
            print(
                f"r_max={r_max:<7} cat={cat}  cost per zone-day: optimal "
                f"{-row['optimal_base_return_per_day']:.3f}, learned "
                f"{-row['learned_base_return_per_day']:.3f}, optimal for the "
                f"learned rates {-row['matched_base_return_per_day']:.3f}; "
                f"learned rates {row['learned_failure_rate_pct_morning']:.2f}% / "
                f"{row['learned_failure_rate_pct_evening']:.2f}%"
            )

    results_dir = os.path.join(args.output_dir, "results", cat_dirname, "exact")
    os.makedirs(results_dir, exist_ok=True)
    with open(
        os.path.join(results_dir, f"exact_{bf_token}.csv"), "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        os.path.join(results_dir, f"exact_{bf_token}.npz"),
        r_max=np.asarray(args.r_max_values),
        categories=np.asarray(active_cats),
        seeds=np.asarray(seeds),
        lowest_reachable_failure_rate_pct=np.asarray(
            [lowest[cat] for cat in active_cats]
        ),
        **arrays,
    )
    print(f"Saved {results_dir}")


if __name__ == "__main__":
    main()
