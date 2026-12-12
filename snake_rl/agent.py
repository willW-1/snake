"""看局面选动作:eps-greedy/greedy"""
from snake_rl.config import TrainConfig
from snake_rl import network

from typing import TYPE_CHECKING

import random

if TYPE_CHECKING:
    import numpy as np

class Agent:
    def __init__(self, net: network.QNetwork, eps_start: float = TrainConfig.eps_start, 
                 eps_end: float = TrainConfig.eps_end, decay_steps: int = TrainConfig.decay_steps, seed: int | None = None):
        """eps must between 0 and 1 eps_start must >= eps_end decay_steps must > 0""" 
        self.net = net
        if not (0 <= eps_start <= 1 and 0 <= eps_end <= 1):
            raise ValueError("eps must between 0 and 1")
        if eps_start < eps_end:
            raise ValueError("eps_start must >= eps_end")
        if decay_steps <= 0:
            raise ValueError("decay_steps must > 0")
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.decay_steps = decay_steps
        self._rng = random.Random(seed)
        self._steps = 0

    def _compute_eps(self):
        """only for compute eps inside class Agent"""
        return max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * self._steps / self.decay_steps)

    def act(self, state: np.ndarray, training: bool = True) -> int:
        """按 ε-greedy 选一个动作，返回 0~3 的 int。
        training=True : 以概率 ε 随机，否则贪心；每调用一次，ε 前进一步。
        training=False: 永远贪心（评估/观战）；ε 与步数都不变。"""
        if not training:
            return self.net.predict(state=state)
        else:
            current_eps = self._compute_eps(self)
            self._steps += 1
            if current_eps > self._rng.random():
                return self._rng.randnint(0, 3)
            else:
                return self.net.predict(state=state)

    @property
    def eps(self) -> float: 
        """current eps, float"""
        return self._compute_eps(self)
