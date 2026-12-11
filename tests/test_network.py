from snake_rl import network

import random
import numpy as np
import pytest
import torch
from pathlib import Path

@pytest.fixture
def weight_file():
    d = Path("models")
    d.mkdir(exist_ok=True)
    p = d / "_test_qnet.pt"
    yield p          
    p.unlink(missing_ok=True) 


def test_size() -> None:
    q = network.QNetwork()
    x1 = torch.randn(8, 15)
    x2 = q(x1)
    assert x2.shape == (8, 4)

def test_predict() -> None:
    q = network.QNetwork()
    ndarr = np.random.rand(15, ).astype(np.float32)
    grads = []
    q.register_forward_hook(lambda m, inp, out: grads.append(out.requires_grad))
    ans = q.predict(ndarr)

    assert type(ans) is int
    assert 0 <= ans <= 3
    assert grads == [False]

def test_save_and_load(weight_file) -> None:
    q1 = network.QNetwork()
    q1.save(weight_file)
    q2 = network.QNetwork()
    q2.load(weight_file)
    x = torch.randn(8, 15)
    with torch.no_grad():
        assert torch.equal(q1(x), q2(x))

def test_clone() -> None:
    q = network.QNetwork()
    cloned = q.clone()
    x = torch.randn(8, 15)
    assert type(cloned) is network.QNetwork
    with torch.no_grad():
        assert torch.equal(q(x), cloned(x))
        next(q.parameters()).add_(100.0)
        assert not torch.equal(q(x), cloned(x))

