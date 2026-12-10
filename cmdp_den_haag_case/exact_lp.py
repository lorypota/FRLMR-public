"""
Exact solution of the Den Haag zone model.

With independent arrival and departure streams, a zone between two
rebalancing instants is a birth-death process on its vehicle count: arrivals
are blocked when the zone is full and departures fail when it is empty. This
script

1. builds that process for every zone, with the same reward and failure count
   as ZoneCMDPEnv,
2. solves it exactly as a linear program over stationary distributions: the
   lowest failure rate each zone and each category can reach, and the best
   policy within every r_max. Zones may use different policies; the bound is
   on the category mean, as in training,
3. evaluates the learned greedy policies exactly in the same model.

Usage:
    uv run cmdp_den_haag_case/exact_lp.py

Output: results/cat5/scale{s}/exact/exact_{bf}.csv (one row per r_max and
category) and exact_{bf}.npz (the same per seed, and per zone).
"""

import argparse
import csv
import os
import pickle

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
from scipy.sparse import block_diag, coo_matrix, csr_matrix, hstack, vstack

from cmdp.config import fmt_token
from cmdp_den_haag_case.config import (
    R_MAX_VALUES,
    build_den_haag_network,
    build_den_haag_scenario,
)
from cmdp_den_haag_case.zone_model import available_zone_actions, occupancy_bin
from common.config import GAMMA

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CSI = 0.3  # fleet-penalty weight, as in ZoneCMDPEnv
HOURS = 12


def period_model(lambda_a, lambda_d, capacity):
    """Twelve-hour transition matrix and expected failures of one period.

    Both are indexed by the number of vehicles after rebalancing.
    """
    n = capacity + 1
    levels = np.arange(capacity)
    Q = np.zeros((n, n))
    Q[levels, levels + 1] = lambda_a
    Q[levels + 1, levels] = lambda_d
    Q[np.arange(n), np.arange(n)] = -Q.sum(axis=1)
    # exp of [[Q, I], [0, 0]] holds exp(Q t) and its integral over the period,
    # the expected time spent at every vehicle count
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = Q
    M[:n, n:] = np.eye(n)
    X = expm(HOURS * M)
    return X[:n, :n], lambda_d * X[:n, n]


class Zone:
    """The CMDP of one zone.

    A decision is taken at the start of period p (0 = morning, 1 = evening)
    with v vehicles and leaves w vehicles in the zone. The linear program has
    one variable per allowed (p, v, w) and one per (p, w), the share of time
    the period starts with w vehicles after rebalancing.
    """

    def __init__(self, capacity, demand_params, params, failure_cost_coef):
        self.capacity = capacity
        self.phi = params["phi"]
        n = capacity + 1
        self.P, self.F = zip(
            *(period_model(a, d, capacity) for a, d in demand_params), strict=True
        )
        self.departures = [HOURS * d for _, d in demand_params]

        # ZoneCMDPEnv uses the evening target for the morning action and vice versa
        targets = [
            (params["evening_target"], params["evening_threshold"]),
            (params["morning_target"], params["morning_threshold"]),
        ]
        occupancy = np.arange(n) / capacity
        # Reward that depends on the vehicles left after rebalancing
        self.level_reward = [
            -CSI * 100 * np.maximum(0.0, np.abs(occupancy - target / 100) - width / 100)
            - failure_cost_coef * self.F[p]
            for p, (target, width) in enumerate(targets)
        ]

        self.moves = [
            (p, v, w) for p in (0, 1) for v in range(n) for w in self.reach(v)
        ]
        m = len(self.moves)
        self.num_variables = m + 2 * n
        move_p, move_v, move_w = np.array(self.moves).T
        moved = move_w != move_v

        def variables(move_values, level_values):
            return np.concatenate([np.broadcast_to(move_values, m), *level_values])

        zero = np.zeros(n)
        # Per-day totals are twice the stationary average over the two periods
        self.operations = variables(2.0 * moved, [zero, zero])
        self.reward = variables(
            -2.0 * GAMMA * self.phi * moved, [2.0 * r for r in self.level_reward]
        )
        self.failures = [
            variables(0.0, [2.0 * self.F[q] if q == p else zero for q in (0, 1)])
            for p in (0, 1)
        ]

        # Rows 0..2n-1: the moves into (p, w) add up to the level variable.
        # Rows 2n..4n-1: the moves out of (p, v) equal what the other period
        # leaves there. Last row: the moves sum to one.
        rows = [move_p * n + move_w, np.arange(2 * n), 2 * n + move_p * n + move_v]
        cols = [np.arange(m), m + np.arange(2 * n), np.arange(m)]
        vals = [np.ones(m), -np.ones(2 * n), np.ones(m)]
        for p in (0, 1):
            # Negligible probabilities are dropped to keep the program sparse
            kept = np.where(self.P[p] > 1e-10, self.P[p], 0.0)
            kept = coo_matrix(kept / kept.sum(axis=1, keepdims=True))
            rows.append(2 * n + (1 - p) * n + kept.col)
            cols.append(m + p * n + kept.row)
            vals.append(-kept.data)
        balance = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(4 * n, self.num_variables),
        )
        total = csr_matrix(variables(1.0, [zero, zero])[None, :])
        self.A_eq = vstack([balance, total]).tocsr()
        self.b_eq = np.append(np.zeros(4 * n), 1.0)

    def after(self, v, action):
        """Vehicles left by an action, exactly as ZoneCMDPEnv.step applies it."""
        delta = int(round(float(action) * self.capacity))
        return min(self.capacity, max(0, v + delta))

    def reach(self, v):
        """Vehicle counts the available actions can leave, starting from v."""
        state = (occupancy_bin(v, self.capacity), 0)
        return sorted({self.after(v, a) for a in available_zone_actions(state)})

    def stationary(self, q_table, start):
        """Stationary distribution, as LP variables, of a learned greedy policy.

        start: vehicles in the zone at the start, as in the simulator.
        """
        n = self.capacity + 1
        left = np.zeros((2, n), dtype=int)  # vehicles left after the action
        for p in (0, 1):
            for v in range(n):
                # The agent's state holds the period that just ended, 1 - p
                state = (occupancy_bin(v, self.capacity), 1 - p)
                actions = available_zone_actions(state)
                q_values = [q_table.get((state, float(a)), 0) for a in actions]
                left[p, v] = self.after(v, actions[int(np.argmax(q_values))])
        step = [self.P[p][left[p]] for p in (0, 1)]
        morning = np.linalg.matrix_power(step[0] @ step[1], 2**14)[start]
        starts = (morning, morning @ step[0])

        index = {move: j for j, move in enumerate(self.moves)}
        x = np.zeros(self.num_variables)
        for p in (0, 1):
            for v in range(n):
                x[index[(p, v, int(left[p, v]))]] = 0.5 * starts[p][v]
            levels = np.bincount(left[p], weights=starts[p], minlength=n)
            x[len(self.moves) + p * n : len(self.moves) + (p + 1) * n] = 0.5 * levels
        return x


class Category:
    """The zones of one category, coupled by the bound on their mean failures."""

    def __init__(self, zones, departures):
        self.zones = zones
        # Expected departures per zone and period, as used by the thresholds
        self.departures = departures
        self.reward = np.concatenate([zone.reward for zone in zones])
        self.failures = [
            np.concatenate([zone.failures[p] for zone in zones]) / len(zones)
            for p in (0, 1)
        ]
        self.A_eq = block_diag([zone.A_eq for zone in zones]).tocsr()
        self.b_eq = np.concatenate([zone.b_eq for zone in zones])
        self.splits = np.cumsum([zone.num_variables for zone in zones])[:-1]

    def summarize(self, x):
        """Long-run averages of a solution x (one block of variables per zone)."""
        parts = list(zip(self.zones, np.split(x, self.splits), strict=True))
        failures = [float(self.failures[p] @ x) for p in (0, 1)]
        return {
            "failures": failures,
            "failure_rate_pct": [
                failures[p] / self.departures[p] * 100 for p in (0, 1)
            ],
            "base_return_per_day": float(self.reward @ x),
            "rebalancing_cost_per_day": sum(
                zone.phi * float(zone.operations @ part) for zone, part in parts
            ),
            "zone_failure_rate_pct": [
                [
                    float(zone.failures[p] @ part) / zone.departures[p] * 100
                    for p in (0, 1)
                ]
                for zone, part in parts
            ],
        }

    def solve(self, failure_bounds=None):
        """Best policies with the mean failures per zone within failure_bounds."""
        result = linprog(
            -self.reward,
            A_ub=None
            if failure_bounds is None
            else csr_matrix(np.array(self.failures)),
            b_ub=failure_bounds,
            A_eq=self.A_eq,
            b_eq=self.b_eq,
            bounds=(0, None),
            method="highs",
        )
        return self.summarize(result.x) if result.status == 0 else None

    def lowest_failure_rate(self):
        """Smallest worst-period failure rate (%) any policies reach."""
        rate = np.array([self.failures[p] / self.departures[p] * 100 for p in (0, 1)])
        # Extra variable t with rate_p(x) <= t; minimize t
        result = linprog(
            np.append(np.zeros(len(self.reward)), 1.0),
            A_ub=hstack([csr_matrix(rate), csr_matrix(-np.ones((2, 1)))]).tocsr(),
            b_ub=np.zeros(2),
            A_eq=hstack([self.A_eq, csr_matrix((len(self.b_eq), 1))]).tocsr(),
            b_eq=self.b_eq,
            bounds=(0, None),
            method="highs",
        )
        return result.x[-1]

    def evaluate(self, q_table, starts):
        """Long-run averages of the greedy policy of a learned Q-table."""
        return self.summarize(
            np.concatenate(
                [
                    zone.stationary(q_table, start)
                    for zone, start in zip(self.zones, starts, strict=True)
                ]
            )
        )


def mean(values):
    """Mean over seeds, ignoring missing ones (nan if all are missing)."""
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)) if np.any(~np.isnan(values)) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demand-scale", type=float, default=0.01)
    parser.add_argument("--r-max-values", nargs="+", type=float, default=R_MAX_VALUES)
    parser.add_argument("--failure-cost-coef", type=float, default=0.0)
    parser.add_argument(
        "--seeds",
        nargs=2,
        type=int,
        default=[100, 110],
        help="Seed range [start, end) of the learned policies to evaluate",
    )
    args = parser.parse_args()

    bf_token = f"bf{fmt_token(args.failure_cost_coef)}"
    demand_dirname = f"scale{fmt_token(args.demand_scale)}"
    scenario = build_den_haag_scenario(demand_scale=args.demand_scale)
    graph = build_den_haag_network(scenario)
    active_cats = scenario["active_cats"]
    boundaries = scenario["boundaries"]
    num_zones = int(boundaries[-1])
    seeds = list(range(args.seeds[0], args.seeds[1]))
    zone_cat = np.repeat(active_cats, np.diff(boundaries))

    zones = [
        Zone(
            graph.nodes[zone]["capacity"],
            scenario["zone_demand_params"][zone],
            scenario["station_params"][zone_cat[zone]],
            args.failure_cost_coef,
        )
        for zone in range(num_zones)
    ]
    starts = [graph.nodes[zone]["bikes"] for zone in range(num_zones)]
    categories = {
        cat: Category(
            zones[boundaries[idx] : boundaries[idx + 1]],
            [HOURS * scenario["demand_params"][idx][p][1] for p in (0, 1)],
        )
        for idx, cat in enumerate(active_cats)
    }
    lowest = {
        cat: category.lowest_failure_rate() for cat, category in categories.items()
    }
    # A zone on its own, measured against its own departures
    zone_lowest = [
        Category([zone], zone.departures).lowest_failure_rate() for zone in zones
    ]
    print("Lowest reachable failure rate (%) per zone:", np.round(zone_lowest, 3))

    # optimal: best policies within the r_max bound
    # learned: greedy policy of each trained Q-table
    # matched: best policies within the failure rates the learned policy reaches
    num_r, num_cats, num_seeds = len(args.r_max_values), len(active_cats), len(seeds)
    names = ("base_return_per_day", "rebalancing_cost_per_day", "failure_rate_pct")
    arrays = {}
    for who, per_seed in (("optimal", ()), ("learned", (num_seeds,))):
        for name in names[:2]:
            arrays[f"{who}_{name}"] = np.full((num_r, num_cats) + per_seed, np.nan)
        arrays[f"{who}_failure_rate_pct"] = np.full(
            (num_r, num_cats) + per_seed + (2,), np.nan
        )
        arrays[f"{who}_zone_failure_rate_pct"] = np.full(
            (num_r, num_zones) + per_seed + (2,), np.nan
        )
    arrays["matched_base_return_per_day"] = np.full(
        (num_r, num_cats, num_seeds), np.nan
    )

    def store(who, r_idx, cat_idx, seed_idx, result):
        for name in names:
            arrays[f"{who}_{name}"][(r_idx, cat_idx) + seed_idx] = result[name]
        for offset, rates in enumerate(result["zone_failure_rate_pct"]):
            arrays[f"{who}_zone_failure_rate_pct"][
                (r_idx, boundaries[cat_idx] + offset) + seed_idx
            ] = rates

    rows = []
    for r_idx, r_max in enumerate(args.r_max_values):
        r_token = f"r{fmt_token(r_max)}"
        for cat_idx, cat in enumerate(active_cats):
            category = categories[cat]
            optimal = category.solve([r_max * d for d in category.departures])
            if optimal is not None:
                store("optimal", r_idx, cat_idx, (), optimal)
            for seed_idx, seed in enumerate(seeds):
                path = os.path.join(
                    SCRIPT_DIR,
                    "q_tables",
                    "cat5",
                    demand_dirname,
                    f"seed{seed}",
                    f"q_table_{r_token}_{bf_token}_cat{cat}.pkl",
                )
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as file:
                    learned = category.evaluate(
                        pickle.load(file),
                        starts[boundaries[cat_idx] : boundaries[cat_idx + 1]],
                    )
                store("learned", r_idx, cat_idx, (seed_idx,), learned)
                # Optimum for the service the learned policy actually delivers
                matched = category.solve(np.array(learned["failures"]) + 1e-9)
                if matched is not None:
                    arrays["matched_base_return_per_day"][r_idx, cat_idx, seed_idx] = (
                        matched["base_return_per_day"]
                    )

            row = {
                "r_max": r_max,
                "category": cat,
                "lowest_reachable_failure_rate_pct": lowest[cat],
                "feasible": optimal is not None,
            }
            for who in ("optimal", "learned"):
                for name in names[:2]:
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
                f"r_max={r_max:<7} cat={cat}  cost per day: optimal "
                f"{-row['optimal_base_return_per_day']:.2f}, learned "
                f"{-row['learned_base_return_per_day']:.2f}, optimal for the "
                f"learned rates {-row['matched_base_return_per_day']:.2f}; "
                f"learned rates {row['learned_failure_rate_pct_morning']:.2f}% / "
                f"{row['learned_failure_rate_pct_evening']:.2f}%",
                flush=True,
            )

    results_dir = os.path.join(SCRIPT_DIR, "results", "cat5", demand_dirname, "exact")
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
        zone_category=zone_cat,
        zone_capacity=np.asarray([zone.capacity for zone in zones]),
        lowest_reachable_failure_rate_pct=np.asarray(
            [lowest[cat] for cat in active_cats]
        ),
        zone_lowest_reachable_failure_rate_pct=np.asarray(zone_lowest),
        **arrays,
    )
    print(f"Saved {results_dir}")


if __name__ == "__main__":
    main()
