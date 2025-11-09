import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Tuple, Optional

class NTKWideMLP(nn.Module):
    # Practical NTK-like parameterization: 1/sqrt(width) scaling per hidden layer.
    def __init__(self, in_dim: int, out_dim: int, width: int = 1024, depth: int = 3):
        super().__init__()
        assert depth >= 2
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.depth = depth

        layers = []
        last = in_dim
        for _ in range(depth-1):
            lin = nn.Linear(last, width, bias=True)
            nn.init.normal_(lin.weight, mean=0.0, std=1.0/np.sqrt(last))
            nn.init.normal_(lin.bias, mean=0.0, std=1.0)
            layers.append(lin)
            last = width
        self.hidden = nn.ModuleList(layers)

        self.out = nn.Linear(last, out_dim, bias=True)
        nn.init.normal_(self.out.weight, mean=0.0, std=1.0/np.sqrt(last))
        nn.init.normal_(self.out.bias, mean=0.0, std=1.0)

    def forward(self, x):
        h = x
        scale = 1.0 / np.sqrt(self.width)
        for lin in self.hidden:
            h = lin(h)
            h = F.relu(h)
            h = h * scale
        y = self.out(h)
        return y

@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 30
    batch_size: int = 128
    width: int = 1024
    depth: int = 3
    device: str = "cpu"

def train_mlp(x_train: np.ndarray, y_train: np.ndarray,
              x_val: Optional[np.ndarray], y_val: Optional[np.ndarray],
              cfg: TrainConfig) -> Tuple[nn.Module, dict]:
    device = torch.device(cfg.device)
    in_dim = x_train.shape[1]
    out_dim = y_train.shape[1]
    net = NTKWideMLP(in_dim, out_dim, width=cfg.width, depth=cfg.depth).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    Xtr = torch.from_numpy(x_train.astype(np.float32)).to(device)
    Ytr = torch.from_numpy(y_train.astype(np.float32)).to(device)
    if x_val is not None and y_val is not None:
        Xva = torch.from_numpy(x_val.astype(np.float32)).to(device)
        Yva = torch.from_numpy(y_val.astype(np.float32)).to(device)
    else:
        Xva = Yva = None

    hist = {"train_mse": [], "val_mse": []}
    net.train()
    for ep in range(cfg.epochs):
        idx = torch.randperm(Xtr.shape[0], device=device)
        for s in range(0, Xtr.shape[0], cfg.batch_size):
            sel = idx[s:s+cfg.batch_size]
            xb, yb = Xtr[sel], Ytr[sel]
            pred = net(xb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred_tr = net(Xtr)
            mse_tr = F.mse_loss(pred_tr, Ytr).item()
            hist["train_mse"].append(mse_tr)
            if Xva is not None:
                net.eval()
                pred_va = net(Xva)
                mse_va = F.mse_loss(pred_va, Yva).item()
                hist["val_mse"].append(mse_va)
                net.train()

    return net, hist

@torch.no_grad()
def predict_mlp(net: nn.Module, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    X = torch.from_numpy(x.astype(np.float32)).to(device)
    net.eval()
    y = net(X).cpu().numpy()
    return y
