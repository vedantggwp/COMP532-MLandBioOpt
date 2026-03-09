"""
COMP532 Assignment 1 — Problem 1: Multi-Armed Bandit Implementation
Replicates Figure 2.1/2.2 from Sutton & Barto for n = 5, 10, 20 arms.
Uses epsilon-greedy action selection with incremental sample-average updates.
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Bandit testbed
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BanditConfig:
    n_arms: int
    n_steps: int
    n_runs: int
    epsilons: tuple


def create_true_values(n_arms: int, rng: np.random.Generator) -> np.ndarray:
    """Sample true action values q*(a) ~ N(0, 1) for each arm."""
    return rng.standard_normal(n_arms)


def select_action(q_estimates: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    """Epsilon-greedy action selection."""
    if rng.random() < epsilon:
        return rng.integers(len(q_estimates))
    else:
        # Break ties randomly among max values
        max_val = np.max(q_estimates)
        max_actions = np.flatnonzero(q_estimates == max_val)
        return rng.choice(max_actions)


def get_reward(true_values: np.ndarray, action: int, rng: np.random.Generator) -> float:
    """Sample reward ~ N(q*(action), 1)."""
    return rng.standard_normal() + true_values[action]


def run_single_bandit(
    n_arms: int,
    n_steps: int,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one bandit task. Returns (rewards, optimal_action_flags) arrays of shape (n_steps,)."""
    true_values = create_true_values(n_arms, rng)
    optimal_action = np.argmax(true_values)

    q_estimates = np.zeros(n_arms)
    action_counts = np.zeros(n_arms, dtype=int)

    rewards = np.empty(n_steps)
    optimal_flags = np.empty(n_steps, dtype=bool)

    for t in range(n_steps):
        action = select_action(q_estimates, epsilon, rng)
        reward = get_reward(true_values, action, rng)

        # Record metrics
        rewards[t] = reward
        optimal_flags[t] = (action == optimal_action)

        # Incremental sample-average update: Q_{n+1} = Q_n + (1/n)(R_n - Q_n)
        action_counts[action] += 1
        step_size = 1.0 / action_counts[action]
        q_estimates = q_estimates.copy()  # immutable update
        q_estimates[action] += step_size * (reward - q_estimates[action])

    return rewards, optimal_flags


def run_experiment(config: BanditConfig, seed: int = 42) -> dict:
    """Run full experiment for all epsilons. Returns dict[epsilon] -> (avg_rewards, pct_optimal)."""
    results = {}
    for eps in config.epsilons:
        all_rewards = np.zeros((config.n_runs, config.n_steps))
        all_optimal = np.zeros((config.n_runs, config.n_steps))

        rng = np.random.default_rng(seed)
        for run in range(config.n_runs):
            rewards, optimal = run_single_bandit(config.n_arms, config.n_steps, eps, rng)
            all_rewards[run] = rewards
            all_optimal[run] = optimal

        avg_rewards = all_rewards.mean(axis=0)
        pct_optimal = all_optimal.mean(axis=0) * 100.0
        results[eps] = (avg_rewards, pct_optimal)
        print(f"  n={config.n_arms}, ε={eps} done")

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

COLORS = {0.0: "green", 0.01: "red", 0.1: "black"}
LABELS = {0.0: "ε = 0 (greedy)", 0.01: "ε = 0.01", 0.1: "ε = 0.1"}


def plot_results(results: dict, n_arms: int, n_steps: int, save_path: str | None = None):
    """Plot average reward and % optimal action (two subplots), matching Figure 2.1."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for eps, (avg_rewards, pct_optimal) in sorted(results.items()):
        color = COLORS.get(eps, None)
        label = LABELS.get(eps, f"ε = {eps}")
        steps = np.arange(1, n_steps + 1)
        ax1.plot(steps, avg_rewards, color=color, label=label, linewidth=0.7)
        ax2.plot(steps, pct_optimal, color=color, label=label, linewidth=0.7)

    ax1.set_ylabel("Average Reward")
    ax1.set_title(f"{n_arms}-Armed Testbed — ε-Greedy Performance ({n_steps} steps)")
    ax1.legend(loc="lower right")
    ax1.set_xlim(0, n_steps)

    ax2.set_ylabel("% Optimal Action")
    ax2.set_xlabel("Steps")
    ax2.legend(loc="lower right")
    ax2.set_ylim(0, 100)
    ax2.set_xlim(0, n_steps)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved plot to {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    epsilons = (0.0, 0.01, 0.1)
    n_steps = 2000
    n_runs = 2000

    for n_arms in (5, 10, 20):
        print(f"\nRunning {n_arms}-armed bandit experiment...")
        config = BanditConfig(n_arms=n_arms, n_steps=n_steps, n_runs=n_runs, epsilons=epsilons)
        results = run_experiment(config)
        plot_results(
            results,
            n_arms,
            n_steps,
            save_path=f"bandit_{n_arms}_arms.png",
        )


if __name__ == "__main__":
    main()
