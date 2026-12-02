"""05: tensor primitives for forward, explicit first-order backward."""
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, tensor, check_grad, main


def linear(x, w, b):
    return x @ w + b


def linear_backward(x, w, b, dy):
    return dy @ w.T, x.T @ dy, dy.sum(0)


def softmax(x, mask=None):
    if mask is not None:
        x = x.masked_fill(~mask, -torch.inf)
    maximum = x.max(-1, keepdim=True).values
    maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    e = torch.exp(x - maximum)
    denom = e.sum(-1, keepdim=True)
    return e / torch.where(denom > 0, denom, torch.ones_like(denom))


def softmax_backward(x, dy):
    p = softmax(x)
    return (p * (dy - (dy * p).sum(-1, keepdim=True)),)


def layernorm(x, gamma, beta, eps=1e-5):
    c = x-x.mean(-1, keepdim=True)
    return c * torch.rsqrt((c*c).mean(-1, keepdim=True)+eps) * gamma + beta


def layernorm_backward(x, gamma, beta, dy, eps=1e-5):
    c = x-x.mean(-1, keepdim=True)
    inv = torch.rsqrt((c*c).mean(-1, keepdim=True)+eps)
    z = c*inv
    g = dy*gamma
    dx = inv*(g-g.mean(-1, keepdim=True)-z*(g*z).mean(-1, keepdim=True))
    axes = tuple(range(x.ndim-1))
    return dx, (dy*z).sum(axes), dy.sum(axes)


def mse(pred, target):
    return ((pred-target)**2).mean()


def negative_ic(pred, target, eps=1e-8):
    """One date, all stocks: regularized Pearson correlation, not rank IC."""
    p, y = pred-pred.mean(), target-target.mean()
    return -(p*y).sum()/torch.sqrt((p.square().sum()+eps)*(y.square().sum()+eps))


def negative_ic_backward(pred, target, eps=1e-8):
    p, y = pred-pred.mean(), target-target.mean()
    a, b, c = p.square().sum()+eps, y.square().sum()+eps, (p*y).sum()
    grad = -(y-c*p/a)/torch.sqrt(a*b)
    return grad-grad.mean()


def mlp_forward(x, w1, b1, w2, b2):
    z = linear(x, w1, b1)
    h = torch.relu(z)
    return linear(h, w2, b2), (x, z, h)


def mlp_backward(cache, weights, dy):
    x, z, h = cache
    w1, w2 = weights
    dh, dw2, db2 = linear_backward(h, w2, None, dy)
    dz = dh*(z > 0)
    dx, dw1, db1 = linear_backward(x, w1, None, dz)
    return dx, dw1, db1, dw2, db2


def check(device='cpu'):
    x, w, b = tensor((4, 3), device), tensor((3, 5), device), tensor((5,), device)
    check_grad(linear, linear_backward, (x, w, b))
    check_grad(softmax, softmax_backward, (tensor((3, 7), device),))
    check_grad(layernorm, layernorm_backward,
               (tensor((2, 3, 5), device), tensor((5,), device), tensor((5,), device)))
    logits = torch.tensor([[1000., 999., -1000.]], device=device)
    close(softmax(logits), torch.softmax(logits, -1))
    close(softmax(logits, torch.zeros_like(logits, dtype=torch.bool)), torch.zeros_like(logits))
    weights = [tensor(shape, device, True) for shape in [(4,3), (3,5), (5,), (5,2), (2,)]]
    out, cache = mlp_forward(*weights)
    dy = torch.randn_like(out)
    expected = torch.autograd.grad(out, weights, dy)
    for a, b in zip(mlp_backward(cache, (weights[1], weights[3]), dy), expected):
        close(a, b)
    p, y = tensor((11,), device, True), tensor((11,), device)
    close(negative_ic_backward(p.detach(), y), torch.autograd.grad(negative_ic(p, y), p)[0])
    # Double precision finite differences provide an additional CPU oracle.
    xx = torch.tensor([[.2, -.3, .7]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v: softmax(v), (xx,))


if __name__ == '__main__':
    main(check)
