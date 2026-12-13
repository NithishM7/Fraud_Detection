"""Small transformer over each user's last 10 transactions."""
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import average_precision_score
from .features import build_offline
from .train import split

def run(df, L=10, epochs=4):
    torch.manual_seed(0)
    X, _ = build_offline(df); tr, _, te = split(len(df))
    X = np.sign(X) * np.log1p(np.abs(X))
    X = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)
    S = np.zeros((len(df), L, X.shape[1]), dtype=np.float32); past = {}
    for i, u in enumerate(df.user_id):
        h = past.setdefault(u, []); h.append(i); del h[:-L]
        S[i, -len(h):] = X[h]
    S, y = torch.from_numpy(S), torch.tensor(df.is_fraud.values, dtype=torch.float32)
    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(X.shape[1], 32); s.pos = nn.Parameter(torch.zeros(L, 32))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, batch_first=True), 2)
            s.out = nn.Linear(32, 1)
        def forward(s, x):
            return s.out(s.enc(s.inp(x) + s.pos)[:, -1]).squeeze(-1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3)
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(tr.stop).split(512):
            loss = nn.functional.binary_cross_entropy_with_logits(net(S[b].to(dev)), y[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep+1} loss={loss.item():.4f}")
    net.eval()
    with torch.no_grad():
        p = torch.cat([net(b.to(dev)).cpu() for b in S[te].split(2048)])
    print("transformer TEST PR-AUC:", round(average_precision_score(y[te], p), 3))
