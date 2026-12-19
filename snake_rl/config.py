"""所有超参数集中在这里：只有数据，没有逻辑。"""

from dataclasses import dataclass


@dataclass
class TrainConfig:
    """一次训练需要的全部参数。"""

    grid_size: int = 12             # 棋盘大小：12x12
    gamma: float = 0.9              # 折扣因子：未来奖励打几折
    lr: float = 1e-3                # 学习率：参数每次拧多大
    batch_size: int = 64            # 每次复习几条经历
    replay_capacity: int = 100_000  # 记忆库最多存多少条
    eps_start: float = 1.0            #初始的随机率
    eps_end: float = 0.05             #最终的
    decay_steps: int = 10_000       #探索阶段步数
    num_episodes: int = 1000          # 训练多少局
    target_sync_steps: int = 500      # 每多少步同步一次目标网络
    seed: int | None = None           # 随机种子（None = 不固定）
    wrap: bool = False              #遇到墙要不要穿越，false不穿
    save_path: str = "models/qnet.pt" #网络保存路径curve_path
    curve_path: str = "runs/curve.png"
