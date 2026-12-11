import numpy as np
from snake_rl import replay
import pytest

def test_len() -> None:
    with pytest.raises(ValueError):
        buf = replay.ReplayBuffer(capacity=0)
    buf = replay.ReplayBuffer(capacity=10)
    state = np.random.rand(15, ).astype(np.float32)
    next_state = np.random.rand(15, ).astype(np.float32)
    for i in range(10):
        buf.push(state=state, action=2, reward=1.0, next_state=next_state, done=False)
        assert len(buf) == i + 1
    buf.push(state=state, action=2, reward=1.0, next_state=next_state, done=False)
    assert len(buf) == 10

def test_in_and_out() -> None:
    buf = replay.ReplayBuffer(capacity=5)
    state = np.random.rand(15, ).astype(np.float32)
    next_state = np.random.rand(15, ).astype(np.float32)
    for i in range(5):
        buf.push(state=state, action=2, reward=float(i), next_state=next_state, done=False)
    buf.push(state=state, action=2, reward=5.0, next_state=next_state, done=False)
    _, _, rewards, _, _ = buf.sample(5)
    assert set(rewards) == {1.0, 2.0, 3.0, 4.0, 5.0}

def test_sample() -> None:
    buf = replay.ReplayBuffer(capacity=10)
    state = np.random.rand(15, ).astype(np.float32)
    next_state = np.random.rand(15, ).astype(np.float32)
    for i in range(10):
        buf.push(state=state, action=2, reward=1.0, next_state=next_state, done=False)
    state, action, reward, next_state, done = buf.sample(8)
    assert state.shape == (8, 15)
    assert state.dtype == np.float32
    assert action.shape == (8, )
    assert action.dtype == np.int64
    assert reward.shape == (8, )
    assert reward.dtype == np.float32
    assert next_state.shape == (8, 15)
    assert next_state.dtype == np.float32
    assert done.shape == (8, )
    assert done.dtype == np.float32
    with pytest.raises(ValueError):
        buf.sample(11)
    with pytest.raises(ValueError):
        buf.sample(0)

def test_pairs_stay_aligned() -> None:
    buf = replay.ReplayBuffer(10)
    for i in range(10):
        state = np.full(15, i, dtype=np.float32)
        action = i % 4
        reward = float(i)
        next_state = np.full(15, i + 100, dtype=np.float32)
        done = bool(i % 2)
        buf.push(state=state, action=action, reward=reward, next_state=next_state, done=done)
    state, action, reward, next_state, done = buf.sample(8)
    for k in range(8):
        index = int(reward[k])
        assert np.all(state[k] == index)
        assert np.all(next_state[k] == index + 100)
        assert action[k] == index % 4
        assert done[k] == bool(index % 2)
        