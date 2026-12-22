import numpy as np
from n_armed_bandit import BanditAgent, GradientBanditAgent

def run_testbed(make_agent, runs: int = 2000, steps: int = 1000, stationary: bool = True):
    rng = np.random.default_rng(0)
    rewards = np.zeros((runs, steps))
    optimal = np.zeros((runs, steps))

    for r in range(runs):
        q_true = rng.normal(0.0, 1.0, size=10)
        agent = make_agent(r)
        for t in range(steps):
            if not stationary:
                q_true += rng.normal(0.0, 0.01, size=10)
            a = agent.select_action()
            reward = float(rng.normal(q_true[a], 1.0))
            agent.update(a, reward)
            rewards[r, t] = reward
            optimal[r, t] = 1.0 if a == int(np.argmax(q_true)) else 0.0

    return rewards.mean(axis=0), optimal.mean(axis=0)


for name, factory in [
    ("eps=0.1 (sample avg)", lambda s: BanditAgent(10, "eps_greedy", eps=0.1, seed=s)),
    ("optimistic Q0=5, eps=0", lambda s: BanditAgent(10, "eps_greedy", eps=0.0, alpha=0.1, initial_q=5.0, seed=s)),
    ("UCB c=2", lambda s: BanditAgent(10, "ucb", c=2.0, seed=s)),
    ("Gradient alpha=0.1", lambda s: GradientBanditAgent(10, alpha=0.1, seed=s)),
]:
    mean_r, opt_pct = run_testbed(factory, runs=500, steps=1000, stationary=True)
    print(f"{name:24s} | final avg reward: {mean_r[-1]:.3f} | final optimal %: {opt_pct[-1]*100:.1f}%")
