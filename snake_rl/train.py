"""训练，组织一切"""
import torch
import torch.nn.functional as F

from snake_rl.agent import Agent
from snake_rl.config import TrainConfig
from snake_rl.env import SnakeEnv
from snake_rl.network import QNetwork
from snake_rl.replay import ReplayBuffer
from snake_rl import reward, state
from snake_rl.plot import plot_training


def td_target(rewards: torch.Tensor,
              next_q: torch.Tensor,
              dones: torch.Tensor,
              gamma: float) -> torch.Tensor:
    """TD 目标：done 的行只保留 r。

    rewards / next_q / dones 形状都是 (batch,)；返回也是 (batch,)。
    """
    return rewards + gamma * next_q * (1 - dones)


def train_step(online: QNetwork,
               target: QNetwork,
               buffer: ReplayBuffer,
               optimizer: torch.optim.Optimizer,
               cfg: TrainConfig) -> float:
    """抽一批 -> 算 loss -> backward -> step。返回 loss 的数值。"""
    states, actions, rewards, next_states, dones = buffer.sample(cfg.batch_size)
    states = torch.as_tensor(states, dtype=torch.float32)
    next_states = torch.as_tensor(next_states, dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.int64)
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    dones = torch.as_tensor(dones, dtype=torch.float32)
    q_all = online(states)
    q_taken = q_all[torch.arange(cfg.batch_size), actions]
    with torch.no_grad():
        next_q = target(next_states).max(dim=1).values
    y = td_target(rewards=rewards, next_q=next_q, dones=dones, gamma=cfg.gamma)
    loss = F.mse_loss(q_taken, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def train(cfg: TrainConfig) -> QNetwork:
    """建立对象，跑完整训练循环，保存权重，返回训练好的网络。"""
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
    env = SnakeEnv(grid_size=cfg.grid_size, seed=cfg.seed, wrap=cfg.wrap)
    online = QNetwork(in_dim=len(state.FEATURES))
    target = online.clone()
    buffer = ReplayBuffer(capacity=cfg.replay_capacity, seed=cfg.seed)
    ag = Agent(net=online, eps_start=cfg.eps_start, eps_end=cfg.eps_end, decay_steps=cfg.decay_steps, seed=cfg.seed)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.lr)

    total_steps = 0
    last_loss: float | None = None
    scores: list[int] = []
    rewards: list[float] = []
    losses: list[float | None] = []
    eps_history: list[float] = []

    for ep in range(cfg.num_episodes):
        obs = env.reset()
        s = state.build(obs)
        ep_return = 0.0
        ep_len = 0

        while not obs.done:
            action = ag.act(s, training=True)
            obs2 = env.step(action)
            r = reward.compute(prev=obs, new=obs2)
            s2 = state.build(obs=obs2)
            buffer.push(state=s, action=action, reward=r, next_state=s2, done=obs2.done)
            obs = obs2
            s = s2
            total_steps += 1
            ep_return += r
            ep_len += 1
            if len(buffer) >= cfg.batch_size:
                loss = train_step(online=online, target=target, buffer=buffer, optimizer=optimizer, cfg=cfg)
                last_loss = loss
            if total_steps % cfg.target_sync_steps == 0:
                target.load_state_dict(online.state_dict())
        scores.append(env.scores)
        rewards.append(ep_return)
        losses.append(last_loss)
        eps_history.append(ag.eps)
    plot_training(scores, rewards, losses, eps_history, cfg.curve_path)
    online.save(cfg.save_path)
    return online


if __name__ == "__main__":
    """
    cfg = TrainConfig(seed=1, replay_capacity=1000, batch_size=100, decay_steps=10000, 
                      num_episodes=1000, target_sync_steps=500, 
                      save_path="models/small_scale_qnet_seed_1.pt", curve_path="runs/small_scale_curve_seed_1.png")
    train(cfg=cfg)
    cfg = TrainConfig(seed=2, replay_capacity=1000, batch_size=100, decay_steps=10000, 
                      num_episodes=1000, target_sync_steps=500, 
                      save_path="models/small_scale_qnet_seed_2.pt", curve_path="runs/small_scale_curve_seed_2.png")
    train(cfg=cfg)
    cfg = TrainConfig(seed=3, replay_capacity=1000, batch_size=100, decay_steps=10000, 
                      num_episodes=1000, target_sync_steps=500, 
                      save_path="models/small_scale_qnet_seed_3.pt", curve_path="runs/small_scale_curve_seed_3.png")
    train(cfg=cfg)
    """
    cfg = TrainConfig(save_path="models/large_scale_qnet_1.pt", curve_path="runs/large_scale_curve_1.png")
    train(cfg=cfg)
