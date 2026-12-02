"""04: exact/histogram Newton regression trees, RF and squared-loss boosting.

CPU-only small-data teaching implementation; Python loops intentionally expose
split costs. No missing-value routing, categorical features or pruning.
"""
from dataclasses import dataclass
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, main


@dataclass
class Node:
    value: float
    feature: int = -1
    threshold: float = 0.
    left: object = None
    right: object = None


class Tree:
    def __init__(self, depth=2, min_leaf=1, reg=0., bins=None, max_features=None):
        self.depth, self.min_leaf, self.reg = depth, min_leaf, reg
        self.bins, self.max_features = bins, max_features

    def fit(self, x, y=None, *, gradient=None, hessian=None):
        x = x.detach().cpu()
        if not bool(torch.isfinite(x).all()) or len(x) == 0:
            raise ValueError('finite nonempty inputs required')
        g = -y.detach().cpu() if gradient is None else gradient.detach().cpu()
        h = torch.ones_like(g) if hessian is None else hessian.detach().cpu()
        if g.ndim != 1 or h.shape != g.shape or bool((h <= 0).any()):
            raise ValueError('scalar regression and strictly positive Hessians required')
        self.cuts = None
        if self.bins is not None:
            # Training-only global bins, deliberately simple equal-width policy.
            self.cuts = [torch.linspace(float(x[:, j].min()), float(x[:, j].max()),
                                        self.bins+1)[1:-1] for j in range(x.shape[1])]
        self.root = self._grow(x, g, h, self.depth)
        return self

    def _grow(self, x, g, h, depth):
        G, H = float(g.sum()), float(h.sum())
        node = Node(-G/(H+self.reg))
        if depth == 0 or len(x) < 2*self.min_leaf:
            return node
        features = torch.randperm(x.shape[1]) if self.max_features else torch.arange(x.shape[1])
        if self.max_features:
            features = features[:self.max_features]
        best, choice = 0., None
        for jf in features:
            j = int(jf)
            if self.cuts is None:
                unique = torch.unique(x[:, j], sorted=True)
                candidates = (unique[:-1]+unique[1:])*.5
                for cut in candidates:
                    left = x[:, j] <= cut
                    n = int(left.sum())
                    if min(n, len(x)-n) < self.min_leaf:
                        continue
                    gl, hl = float(g[left].sum()), float(h[left].sum())
                    score = .5*(gl*gl/(hl+self.reg)+(G-gl)**2/(H-hl+self.reg)-G*G/(H+self.reg))
                    if score > best:
                        best, choice = score, (j, float(cut))
            else:
                cuts = self.cuts[j]
                ids = torch.bucketize(x[:, j].contiguous(), cuts, right=False)
                count, hg, hh = [torch.zeros(len(cuts)+1) for _ in range(3)]
                for row, bid in enumerate(ids.tolist()):
                    count[bid] += 1
                    hg[bid] += g[row]
                    hh[bid] += h[row]
                nc, gc, hc = count.cumsum(0), hg.cumsum(0), hh.cumsum(0)
                for k, cut in enumerate(cuts):
                    if min(float(nc[k]), len(x)-float(nc[k])) < self.min_leaf:
                        continue
                    gl, hl = float(gc[k]), float(hc[k])
                    score = .5*(gl*gl/(hl+self.reg)+(G-gl)**2/(H-hl+self.reg)-G*G/(H+self.reg))
                    if score > best:
                        best, choice = score, (j, float(cut))
        if choice is not None:
            node.feature, node.threshold = choice
            take = x[:, node.feature] <= node.threshold
            node.left = self._grow(x[take], g[take], h[take], depth-1)
            node.right = self._grow(x[~take], g[~take], h[~take], depth-1)
        return node

    def predict(self, x):
        def one(row):
            node = self.root
            while node.feature >= 0:
                node = node.left if float(row[node.feature]) <= node.threshold else node.right
            return node.value
        return torch.tensor([one(row) for row in x.detach().cpu()], dtype=x.dtype)


class Forest:
    def fit(self, x, y, trees=5, depth=2, max_features=1):
        self.trees = []
        for _ in range(trees):
            ids = torch.randint(len(x), (len(x),))
            self.trees.append(Tree(depth=depth, max_features=max_features).fit(x[ids], y[ids]))
        return self

    def predict(self, x):
        return torch.stack([t.predict(x) for t in self.trees]).mean(0)


class Boosting:
    def fit(self, x, y, rounds=5, lr=.2, depth=2, bins=None):
        self.base, self.lr, self.trees = float(y.mean()), lr, []
        pred = torch.full_like(y, self.base)
        for _ in range(rounds):
            tree = Tree(depth=depth, bins=bins).fit(x, gradient=pred-y, hessian=torch.ones_like(y))
            pred += lr*tree.predict(x)
            self.trees.append(tree)
        return self

    def predict(self, x):
        result = torch.full((len(x),), self.base, dtype=x.dtype)
        for tree in self.trees:
            result += self.lr*tree.predict(x)
        return result


def check(device='cpu'):
    # Trees run on CPU even when the suite also verifies MPS neural operations.
    x = torch.tensor([[0.], [1.], [2.], [3.]])
    y = torch.tensor([0., 0., 2., 2.])
    for bins in [None, 2]:
        tree = Tree(depth=1, bins=bins).fit(x, y)
        close(tree.predict(x), y)
        assert tree.root.feature == 0 and tree.root.threshold == 1.5
        boost = Boosting().fit(x, y, rounds=4, depth=1, bins=bins)
        assert ((boost.predict(x)-y)**2).mean() < ((y.mean()-y)**2).mean()
    close(Tree(depth=0, reg=1.).fit(x, gradient=torch.tensor([-1., -1., -1., -1.]),
                                  hessian=torch.ones(4)).predict(x), torch.full((4,), .8))
    forest = Forest().fit(x, y)
    assert torch.isfinite(forest.predict(x)).all()
    close(Tree(depth=4).fit(torch.ones_like(x), y).predict(x), torch.ones(4))


if __name__ == '__main__':
    main(check)
