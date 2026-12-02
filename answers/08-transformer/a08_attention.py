"""08: attention, multihead block, explicit attention VJP and online forward."""
import math
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, tensor, main
from a05_neural_network import softmax, layernorm


def attention(q, k, v, mask=None):
    p = softmax(q @ k.transpose(-1, -2)/math.sqrt(q.shape[-1]), mask)
    return p @ v, p


def attention_backward(q, k, v, dy, mask=None):
    _, p = attention(q, k, v, mask)
    dp = dy @ v.transpose(-1, -2)
    ds = p*(dp-(dp*p).sum(-1, keepdim=True))
    scale = 1/math.sqrt(q.shape[-1])
    return ds @ k*scale, ds.transpose(-1, -2) @ q*scale, p.transpose(-1, -2) @ dy


def multihead(x, wq, wk, wv, wo, heads, mask=None):
    b, n, width = x.shape
    if width % heads:
        raise ValueError('width must be divisible by heads')
    def split(w):
        return (x @ w).reshape(b, n, heads, width//heads).transpose(1, 2)
    out = attention(split(wq), split(wk), split(wv), mask)[0]
    return out.transpose(1, 2).contiguous().reshape(b, n, width) @ wo


def sinusoidal(length, width, device='cpu'):
    if width % 2:
        raise ValueError('this minimal reference requires even width')
    positions = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    rates = torch.exp(torch.arange(0, width, 2, device=device)*(-math.log(10000.)/width))
    out = torch.empty(length, width, device=device)
    out[:, 0::2], out[:, 1::2] = torch.sin(positions*rates), torch.cos(positions*rates)
    return out


def transformer(x, attn_weights, ff_weights, norm_params, heads, mask=None):
    """Pre-norm deterministic block; no dropout, no token embedding."""
    g1, b1, g2, b2 = norm_params
    x = x+multihead(layernorm(x, g1, b1), *attn_weights, heads, mask)
    w1, b1f, w2, b2f = ff_weights
    return x+torch.relu(layernorm(x, g2, b2) @ w1+b1f) @ w2+b2f


def online_attention(q, k, v, block=3, mask=None):
    """No full NxN allocation; FP32, no dropout; this is NOT a fused kernel."""
    shape = (*q.shape[:-1], 1)
    m = q.new_full(shape, -torch.inf)
    denom = q.new_zeros(shape)
    acc = q.new_zeros((*q.shape[:-1], v.shape[-1]))
    for start in range(0, k.shape[-2], block):
        end = start+block
        scores = q @ k[..., start:end, :].transpose(-1, -2)/math.sqrt(q.shape[-1])
        if mask is not None:
            scores = scores.masked_fill(~mask[..., start:end], -torch.inf)
        new_m = torch.maximum(m, scores.max(-1, keepdim=True).values)
        safe_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
        alpha = torch.exp(m-safe_m)
        p = torch.exp(scores-safe_m)
        acc = acc*alpha+p @ v[..., start:end, :]
        denom = denom*alpha+p.sum(-1, keepdim=True)
        m = new_m
    return acc/torch.where(denom > 0, denom, torch.ones_like(denom))


def check(device='cpu'):
    q, k, v = [tensor((2, 2, 7, 4), device, True) for _ in range(3)]
    mask = torch.ones(7, 7, device=device, dtype=torch.bool).tril()
    mask[0] = False  # Explicitly supported: all-masked query produces zeros.
    y = attention(q, k, v, mask)[0]
    dy = torch.randn_like(y)
    expected = torch.autograd.grad(y, (q, k, v), dy)
    for a, b in zip(attention_backward(q, k, v, dy, mask), expected):
        close(a, b)
    for block in [1, 3, 16]:
        close(online_attention(q, k, v, block, mask), y)
    valid_mask = torch.ones(7, 7, device=device, dtype=torch.bool).tril()
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=valid_mask)
    close(attention(q, k, v, valid_mask)[0], ref)
    x = tensor((2, 7, 8), device, True)+sinusoidal(7, 8, device)
    aw = [tensor((8, 8), device, True) for _ in range(4)]
    ff = [tensor(s, device, True) for s in [(8, 12), (12,), (12, 8), (8,)]]
    norms = [torch.ones(8, device=device), torch.zeros(8, device=device)]*2
    out = transformer(x, aw, ff, norms, 2, valid_mask)
    assert out.shape == x.shape
    assert all(torch.isfinite(g).all() for g in torch.autograd.grad(out.square().sum(), aw+ff))
    perturbed = x.detach().clone()
    perturbed[:, -1] += 10
    close(multihead(x, *aw, 2, valid_mask)[:, :-1], multihead(perturbed, *aw, 2, valid_mask)[:, :-1])


if __name__ == '__main__':
    main(check)
