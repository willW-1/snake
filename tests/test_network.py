from snake_rl import network

import random
import numpy as np
import pytest
import torch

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

def test_save_and_load(tmp_path) -> None:
    q1 = network.QNetwork()
    weightfile = tmp_path / "qnet.pth"
    q1.save(weightfile)
    q2 = network.QNetwork()
    q2.load(weightfile)
    x = torch.randn(8, 15)
    with torch.no_grad():
        assert torch.equal(q1(x), q2(x))

def test_clone() -> None:
    q = network.QNetwork()
    cloned = q.clone()
    x = torch.randn(8, 15)
    with torch.no_grad():
        assert torch.equal(q(x), cloned(x))
        next(q.parameters()).add_(100.0)
        assert not torch.equal(q(x), cloned(x))

