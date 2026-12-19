from pathlib import Path
import pytest
import torch
import math
import numpy as np

from snake_rl import train
from snake_rl.replay import ReplayBuffer
from snake_rl.config import TrainConfig
from snake_rl.network import QNetwork

@pytest.fixture
def weight_file():
    d = Path("models")
    d.mkdir(exist_ok=True)
    p = d / "_test_train_qnet.pt"
    yield p          
    p.unlink(missing_ok=True) 
@pytest.fixture
def curve_file():
    d = Path("runs")
    d.mkdir(exist_ok=True)
    p = d / "_test_curve.png"
    yield p
    p.unlink(missing_ok=True)

def test_td_target_done_mask() -> None:
    r = torch.tensor([1.0, 1.0])
    next_q = torch.tensor([10.0, 5.0])
    dones1 = torch.tensor([1.0, 0.0])
    dones2 = torch.tensor([0.0, 1.0])
    dones3 = torch.tensor([1.0, 1.0])
    dones4 = torch.tensor([0.0, 0.0])
    gamma = 1.0
    assert torch.allclose(train.td_target(r, next_q, dones1, gamma), torch.tensor([1.0, 6.0]))
    assert torch.allclose(train.td_target(r, next_q, dones2, gamma), torch.tensor([11.0, 1.0]))
    assert torch.allclose(train.td_target(r, next_q, dones3, gamma), torch.tensor([1.0, 1.0]))
    assert torch.allclose(train.td_target(r, next_q, dones4, gamma), torch.tensor([11.0, 6.0]))
    gamma = 0.9
    assert torch.allclose(train.td_target(r, next_q, dones4, gamma), torch.tensor([10.0, 5.5]))   

def test_train_step() -> None:
    buf = ReplayBuffer(capacity=20)
    online = QNetwork()
    target = online.clone()
    state = np.random.rand(15, ).astype(np.float32)
    for _ in range(20):
        buf.push(state=state, action=1, reward=1.0, next_state=state, done=False)
    opt = torch.optim.Adam(online.parameters(), lr=1e-3)
    cfg = TrainConfig(batch_size=12)
    before_online = {k: v.clone() for k, v in online.state_dict().items()}
    before_target = {k: v.clone() for k, v in target.state_dict().items()}
    loss = train.train_step(online=online, target=target, buffer=buf, optimizer=opt, cfg=cfg)

    assert isinstance(loss, float) and math.isfinite(loss)
    assert all(not torch.equal(before_online[k], online.state_dict()[k]) for k in before_online)
    assert all(torch.equal(before_target[k], target.state_dict()[k]) for k in before_target)

def test_train_smoke(weight_file, curve_file) -> None:
    cfg = TrainConfig(
        num_episodes=6, batch_size=2, grid_size=5,
        replay_capacity=200, decay_steps=50, target_sync_steps=5, seed=0,
        save_path=weight_file, curve_path=curve_file
    )
    net = train.train(cfg)
    assert isinstance(net, QNetwork)
    assert Path(cfg.save_path).exists()
    assert Path(cfg.curve_path).exists()
