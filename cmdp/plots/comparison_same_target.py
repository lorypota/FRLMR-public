"""
Cost of reward shaping and of the constraint at the same target.

For each bound r_max, picks the cheapest reward weight beta whose worst
per-category failure rate, averaged over seeds, stays within the bound, and
prints its service cost next to that of the constraint. Both methods keep the
failure penalty (the constraint at bf=1.0). Service cost is rebalancing cost
plus fleet / 100.

Needs the per-category failure rates saved by beta/evaluation.py.

Usage:
    uv run cmdp/plots/comparison_same_target.py --categories 5
"""

import argparse
import os

import numpy as np

from beta.config import BETAS
from cmdp.config import R_MAX_VALUES

PLOT_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--categories", default=5, type=int)
args = parser.parse_args()
M = args.categories

BETA_DIR = os.path.join(PLOT_DIR, "..", "..", "beta", "results", f"cat{M}", "eval")
CMDP_DIR = os.path.join(PLOT_DIR, "..", "results", f"cat{M}", "eval")


def beta_array(name):
    return np.load(os.path.join(BETA_DIR, f"{name}_10seeds.npy"))


def cmdp_array(name):
    return np.load(os.path.join(CMDP_DIR, f"{name}_10seeds_bf1.0.npy"))


# Worst failure rate (%) over categories and periods, and service cost, per seed
beta_worst = beta_array("failure_rate_pct_per_cat_period").max(axis=(2, 3))
beta_cost = beta_array("cost_reb") + beta_array("cost_bikes") / 100
cmdp_worst = cmdp_array("max_failure_rate_per_period").max(axis=2)
cmdp_cost = cmdp_array("cost_reb") + cmdp_array("cost_bikes") / 100

print("r_max (%) | constraint: worst (%), cost | reward shaping: beta, worst (%), cost")
for r_idx, r_max in enumerate(R_MAX_VALUES):
    line = f"{r_max * 100:9.2f} | {cmdp_worst[r_idx].mean():6.2f} {cmdp_cost[r_idx].mean():6.1f} |"
    meets = [b for b in range(len(BETAS)) if beta_worst[b].mean() <= r_max * 100]
    if meets:
        best = min(meets, key=lambda b: beta_cost[b].mean())
        line += f" {BETAS[best]:4.1f} {beta_worst[best].mean():6.2f} {beta_cost[best].mean():6.1f}"
    else:
        line += " no beta meets this bound"
    print(line)
