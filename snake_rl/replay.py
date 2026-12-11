"""存经历，随机抽取用于训练"""
import numpy as np
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must > 0")
        self._rng = random.Random(seed)
        self.buf = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buf)
    
    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """action int64, else float32; if len < batch size then raise error, REMEMBER to check before call
           order: state, action, reward, next_state, done
        """
        if batch_size > len(self.buf):
            raise ValueError("还没存够数据，无法sample")
        if batch_size <= 0:
            raise ValueError("batch_size must > 0")
        batch = self._rng.sample(self.buf, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return(
            np.asarray(state, dtype=np.float32),
            np.asarray(action, dtype=np.int64),
            np.asarray(reward, dtype=np.float32),
            np.asarray(next_state, dtype=np.float32),
            np.asarray(done, dtype=np.float32)
        )

