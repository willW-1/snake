"""Q 网络：状态 → 4 个 Q 值；封装张量转换与 save/load"""
import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, in_dim: int = 15, out_dim: int = 4, hidden: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, in_dim) → (batch, out_dim)。call实例化的对象之后执行的，不做任何 numpy 转换。"""
        return self.net(x)

    @torch.no_grad()
    def predict(self, state: np.ndarray) -> int:
        """(in_dim,) numpy → 动作编号。agent.py 只调这个，所以它不用懂 torch。"""
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        state_tensor = state_tensor.unsqueeze(0)
        q = self(state_tensor)
        return q.argmax(dim=1).item()

    def save(self, path) -> None:
        torch.save(self.state_dict(), path)

    def load(self, path) -> None: 
        state_dict = torch.load(path, map_location="cpu")
        self.load_state_dict(state_dict)

    def clone(self) -> "QNetwork":
        new = QNetwork(in_dim=self.in_dim, out_dim=self.out_dim, hidden=self.hidden)
        new.load_state_dict(self.state_dict())
        return new
