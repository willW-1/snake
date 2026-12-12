import pytest
import numpy as np
from snake_rl.agent import Agent
from snake_rl import network

def test_init() -> None:
    qnet = network.QNetwork()
    with pytest.raises(ValueError):
        agent = Agent(net=qnet, eps_start=-1.0)
    with pytest.raises(ValueError):
        agent = Agent(net=qnet, eps_end=2.0)
    with pytest.raises(ValueError):
        agent = Agent(net=qnet, eps_start=0.2, eps_end= 0.5)
    with pytest.raises(ValueError):
        agent = Agent(net=qnet, decay_steps = 0)

def test_eps_decrease() -> None:
    qnet = network.QNetwork()
    agent = Agent(net=qnet, eps_end=0.1, decay_steps=10)
    ndarr = np.random.rand(15, ).astype(np.float32)
    for _ in range(10):
        agent.act(state=ndarr, training=True)
    assert 0.1 == pytest.approx(agent.eps)
    for _ in range(100):
        agent.act(state=ndarr, training=True)
    assert 0.1 == pytest.approx(agent.eps)

def test_evaluate_mode() -> None:
    qnet = network.QNetwork()
    agent = Agent(net=qnet, eps_end=0.1, decay_steps=10)
    ndarr = np.random.rand(15, ).astype(np.float32)
    assert agent.act(state=ndarr, training=False) == qnet.predict(state=ndarr)

def test_traing_mode() -> None:
    qnet = network.QNetwork()
    agent = Agent(net=qnet)
    moves = set()
    ndarr = np.random.rand(15, ).astype(np.float32)
    for _ in range(500):
        moves.add(agent.act(state=ndarr, training=True))
    assert moves == {0, 1, 2, 3}

def test_agent_stay_aligned_with_same_seed() -> None:
    qnet1 = network.QNetwork()
    agent1 = Agent(net=qnet1, seed=1234)
    qnet2 = network.QNetwork()
    agent2 = Agent(net=qnet2, seed=1234)
    for _ in range(50):
        ndarr = np.random.rand(15, ).astype(np.float32)
        assert agent1.act(state=ndarr, training=True) == agent2.act(state=ndarr, training=True)

def test_act_return_value_range() -> None:
    qnet = network.QNetwork()
    agent = Agent(net=qnet)
    ndarr = np.random.rand(15, ).astype(np.float32)
    for _ in range(100):
        a1 = agent.act(state=ndarr, training=True)
        a2 = agent.act(state=ndarr, training=False)
        assert 0 <= a1 <= 3 and type(a1) is int
        assert 0 <= a2 <= 3 and type(a2) is int

def test_eps_doesnt_change_in_evaluate_mode() -> None:
    qnet = network.QNetwork()
    agent = Agent(net=qnet)
    ndarr = np.random.rand(15, ).astype(np.float32)
    eps = agent.eps
    for _ in range(100):
        agent.act(state=ndarr, training=False)
        assert eps == agent.eps

def test_eps_read_only() -> None:
    qnet = network.QNetwork()
    agent = Agent(net=qnet)
    with pytest.raises(AttributeError):
        agent.eps = 0.5
