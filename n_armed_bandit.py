import numpy as np

class BanditAgent:
    def __init__(self, n_arms : int, policy : str = "eps_greedy", eps : float = 0.1, c : float = 2.0, alpha : float | None = None, initial_q : float = 0.0, seed : int = 42):
        self.n_arms = n_arms
        self.policy = policy
        self.eps = eps
        self.c = c
        self.alpha = alpha
        self.q = np.full(n_arms, initial_q, dtype = float)
        self.n = np.zeros(n_arms, dtype = int)
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def _tie_break_argmax(self, values : np.ndarray) -> int :
        max_val = np.max(values)
        candidates = np.flatnonzero(np.isclose(values, max_val))
        return int(self.rng.choice(candidates))

    def select_action(self) -> int :
        self.t += 1

        if self.policy == "ucb" :
            unvisited = np.flatnonzero(self.n == 0)
            if len(unvisited) > 0:
                return int(unvisited[0])
            bonus = self.c * np.sqrt(np.log(self.t)/self.n)
            return self._tie_break_argmax(self.q + bonus)

        if self.rng.random() < self.eps:
            return int(self.rng.integers(0, self.n_arms))
        return self._tie_break_argmax(self.q)

    def update(self, action : int, reward : float):
        self.n[action] += 1
        step = (1.0/self.n[action]) if self.alpha is None else self.alpha
        self.q[action] += step * (reward - self.q[action])


class GradientBanditAgent:
    def __init__(self, n_arms : int, alpha : float = 0.1, use_baseline : bool = True, seed :int = 42):
        self.n_arms = n_arms
        self.alpha = alpha
        self.use_baseline = use_baseline
        self.h = np.zeros(n_arms, dtype = float)
        self.avg_reward = 0.0
        self.t = 0
        self.rng = np.random.default_rng(seed)

    def _probs(self) -> np.ndarray:
        shifted = self.h - np.max(self.h)
        exp_h = np.exp(shifted)
        return exp_h / np.sum(exp_h)

    def select_action(self) -> int:
        probs = self._probs()
        return int(self.rng.choice(self.n_arms, p = probs))

    def update(self, action : int, reward : float) -> None:
        self.t += 1
        probs = self._probs()
        baseline = self.avg_reward if self.use_baseline else 0.0
        one_hot = np.zeros(self.n_arms, dtype = float)
        one_hot[action] = 1.0
        self.h += self.alpha * (reward - baseline) * (one_hot - probs)
        if self.use_baseline:
            self.avg_reward += (reward - self.avg_reward) / self.t
    