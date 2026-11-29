"""Side check (NOT part of the pipeline): BPR-MF with UNIFORM negative sampling.

    uv run python scripts/bpr_side_check.py

The pipeline's BPR (steam/ranking.py) uses `implicit`, whose CPU sampler draws the negative
game from the list of interactions, so popular games are drawn more often and pushed down.
Rendle (2009) samples negatives uniformly. This script trains that version on the same
train split and scores it on the same ranking protocols. It reads artifacts/ and writes
nothing; no other result in the project depends on it.

Limits: one seed, three settings, 20 epochs (validation was still improving), and negatives
are uniform over the warm catalog without excluding the user's own played games.
Each setting reports the epoch with the best VALID NDCG@10; pick the setting on VALID too.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from steam import metrics  # noqa: E402
from steam.config import ART, SEED  # noqa: E402

SETTINGS = [(32, 1e-4), (64, 1e-3), (64, 1e-4)]      # (K, lambda)
EPOCHS, LR, BATCH = 20, 0.005, 65536
torch.set_num_threads(8)


def evaluate(score, R, k):
    cands = np.concatenate([R["pos"][:, None], R["negs"]], 1)
    S = score(R["users"], cands)
    r = metrics.ranking_report(S[:, 0], S[:, 1:], ks=(k,))
    return {n: round(v, 4) for n, v in r.items()}


def main():
    tr = pd.read_parquet(ART / "train.parquet")
    p = tr[tr.played == 1]
    st = pd.read_json(ART / "split_stats.json", typ="series")
    nu, ni = int(st.n_users), int(st.n_items)
    u, i = torch.from_numpy(p.u.values.astype(np.int64)), torch.from_numpy(p.i.values.astype(np.int64))
    pop = np.bincount(p.i.values, minlength=ni)
    warm = torch.from_numpy(np.setdiff1d(np.arange(ni), np.load(ART / "cold_items.npy")))
    R = {n: dict(np.load(ART / f"rank_{n}.npz")) for n in ["valid", "test", "hard"]}

    popular = lambda users, cands: pop[cands].astype(float)      # sanity check against the notebook
    print("popularity  test", evaluate(popular, R["test"], 10), " hard", evaluate(popular, R["hard"], 3))

    for K, lam in SETTINGS:
        torch.manual_seed(SEED)
        P, Q, B = torch.nn.Embedding(nu, K), torch.nn.Embedding(ni, K), torch.nn.Embedding(ni, 1)
        for e in (P, Q):
            torch.nn.init.normal_(e.weight, std=0.05)
        torch.nn.init.zeros_(B.weight)
        opt = torch.optim.Adam([*P.parameters(), *Q.parameters(), *B.parameters()], lr=LR)
        best = (-1.0,)
        for epoch in range(1, EPOCHS + 1):
            perm = torch.randperm(len(u))
            for s in range(0, len(u), BATCH):
                b = perm[s:s + BATCH]
                uu, ii = u[b], i[b]
                jj = warm[torch.randint(len(warm), (len(b),))]                      # uniform negatives
                pu, qi, qj = P(uu), Q(ii), Q(jj)
                x = (B(ii) - B(jj)).squeeze(1) + (pu * (qi - qj)).sum(1)
                reg = (pu ** 2).sum(1) + (qi ** 2).sum(1) + (qj ** 2).sum(1)
                loss = torch.nn.functional.softplus(-x).mean() + lam * reg.mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                Pn, Qn, Bn = P.weight.numpy(), Q.weight.numpy(), B.weight.numpy()[:, 0]
                score = lambda users, c: np.einsum("uk,unk->un", Pn[users], Qn[c]) + Bn[c]
                v = evaluate(score, R["valid"], 10)
                if v["NDCG@10"] > best[0]:
                    best = (v["NDCG@10"], epoch, evaluate(score, R["test"], 10), evaluate(score, R["hard"], 3))
        print(f"K={K} lambda={lam}: best epoch {best[1]}/{EPOCHS}  valid NDCG@10 {best[0]}"
              f"\n    test {best[2]}\n    hard {best[3]}", flush=True)


if __name__ == "__main__":
    main()
