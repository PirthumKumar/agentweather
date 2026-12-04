"""Deep-learning family: LSTM (PyTorch) on the last 24 hours of base variables + clock features."""
from __future__ import annotations
 
import logging
 
import numpy as np
import pandas as pd
 
from .. import config as C
from ..features.engineering import SEQ_COLS
from .base import BaseModel, clip_pred
 
log = logging.getLogger(__name__)
 
try:
    import torch
    from torch import nn
 
    TORCH_OK = True
except Exception:  # pragma: no cover
    TORCH_OK = False
 
 
if TORCH_OK:
 
    class _Net(nn.Module):
        def __init__(self, n_in: int, hidden: int = 48):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(hidden, 1)
 
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :])).squeeze(-1)
 
 
class LSTMModel(BaseModel):
    family = "deep_learning"
    name = "lstm"
    EPOCHS = 20
    PATIENCE = 4
 
    def __init__(self, metric: str):
        super().__init__(metric)
        self.state = None
 
    # ---- helpers
    def _seqs(self, X: np.ndarray, pos: np.ndarray) -> np.ndarray:
        L = C.SEQ_LEN
        return np.stack([X[p - L + 1: p + 1] for p in pos])
 
    def _device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # uses a GPU if you have one
 
    def fit(self, df, train_end):
        if not TORCH_OK:
            raise ImportError("PyTorch is not installed")
        torch.manual_seed(C.SEED)
        np.random.seed(C.SEED)
        feats = df[SEQ_COLS].astype(float)
        fit_part = feats.loc[:train_end]
        self.mu, self.sd = fit_part.mean().values, fit_part.std().replace(0, 1).fillna(1).values
        X = ((feats.values - self.mu) / self.sd).astype("float32")
        y_all = df[f"target_{self.metric}"].values
        cutoff = train_end - pd.Timedelta(hours=C.HORIZON)
        pos_all = np.where((df.index <= cutoff) & ~np.isnan(y_all))[0]
        pos_all = pos_all[pos_all >= C.SEQ_LEN - 1][-C.LSTM_MAX_ROWS:]   # newest year only
        self.y_mu, self.y_sd = float(np.nanmean(y_all[pos_all])), float(np.nanstd(y_all[pos_all]) or 1.0)
        n_val = max(24, int(0.1 * len(pos_all)))
        tr_pos, va_pos = pos_all[:-n_val - C.HORIZON], pos_all[-n_val:]   # gap avoids overlap
        dev = self._device()
        net = _Net(X.shape[1]).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        Xtr = torch.tensor(self._seqs(X, tr_pos)).to(dev)
        ytr = torch.tensor(((y_all[tr_pos] - self.y_mu) / self.y_sd).astype("float32")).to(dev)
        Xva = torch.tensor(self._seqs(X, va_pos)).to(dev)
        yva = torch.tensor(((y_all[va_pos] - self.y_mu) / self.y_sd).astype("float32")).to(dev)
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.EPOCHS):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), 64):
                idx = perm[i: i + 64]
                opt.zero_grad()
                loss_fn(net(Xtr[idx]), ytr[idx]).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_fn(net(Xva), yva))
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.PATIENCE:
                    break
        self.state = best_state
        self.n_in = X.shape[1]
        return self
 
    def predict_origins(self, df, origins):
        net = _Net(self.n_in)
        net.load_state_dict(self.state)
        net.eval()
        feats = df[SEQ_COLS].astype(float)
        X = ((feats.fillna(feats.mean()).values - self.mu) / self.sd).astype("float32")
        pos = df.index.get_indexer(origins)
        ok = pos >= C.SEQ_LEN - 1
        out = np.full(len(origins), np.nan)
        if ok.any():
            with torch.no_grad():
                p = net(torch.tensor(self._seqs(X, pos[ok]))).numpy()
            out[ok] = p * self.y_sd + self.y_mu
        return pd.Series(clip_pred(self.metric, out), index=origins, name=self.metric)
 
    # keep the pickle torch-version independent: store plain arrays only
    def __getstate__(self):
        return self.__dict__.copy()
