"""06: RNN/LSTM/GRU with explicit single-step VJPs and full BPTT.

Conventions: batch first within a step; sequence [T,B,D]; reset-before GRU.
"""
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, tensor, main


def parameters(kind, d, h, device='cpu'):
    shapes = ({'Wg': (d+h, 2*h), 'bg': (2*h,), 'Wn': (d+h, h), 'bn': (h,)}
              if kind == 'gru' else {'W': (d+h, h*(4 if kind == 'lstm' else 1)),
                                      'b': (h*(4 if kind == 'lstm' else 1),)})
    return {k: tensor(v, device, True) for k, v in shapes.items()}


def step(kind, x, h, c, p):
    u = torch.cat((x, h), -1)
    if kind == 'rnn':
        out = torch.tanh(u @ p['W']+p['b'])
        return out, c, (u, out, x.shape[-1])
    if kind == 'lstm':
        ai, af, ag, ao = (u @ p['W']+p['b']).chunk(4, -1)
        i, f, g, o = ai.sigmoid(), af.sigmoid(), ag.tanh(), ao.sigmoid()
        cn = f*c+i*g
        hn = o*cn.tanh()
        return hn, cn, (u, c, i, f, g, o, cn, x.shape[-1])
    r, z = (u @ p['Wg']+p['bg']).sigmoid().chunk(2, -1)
    v = torch.cat((x, r*h), -1)
    n = (v @ p['Wn']+p['bn']).tanh()
    hn = z*h+(1-z)*n
    return hn, c, (u, v, h, r, z, n, x.shape[-1])


def step_backward(kind, cache, p, dh, dc):
    if kind == 'rnn':
        u, out, d = cache
        dz = dh*(1-out*out)
        du = dz @ p['W'].T
        return du[:, :d], du[:, d:], dc, {'W': u.T@dz, 'b': dz.sum(0)}
    if kind == 'lstm':
        u, c, i, f, g, o, cn, d = cache
        tc = cn.tanh()
        dcn = dc+dh*o*(1-tc*tc)
        dz = torch.cat((dcn*g*i*(1-i), dcn*c*f*(1-f),
                        dcn*i*(1-g*g), dh*tc*o*(1-o)), -1)
        du = dz @ p['W'].T
        return du[:, :d], du[:, d:], dcn*f, {'W': u.T@dz, 'b': dz.sum(0)}
    u, v, h, r, z, n, d = cache
    dn = dh*(1-z)*(1-n*n)
    dv = dn @ p['Wn'].T
    dr = dv[:, d:]*h*r*(1-r)
    dz = dh*(h-n)*z*(1-z)
    dg = torch.cat((dr, dz), -1)
    du = dg @ p['Wg'].T
    dx = du[:, :d]+dv[:, :d]
    dhprev = dh*z+du[:, d:]+dv[:, d:]*r
    return dx, dhprev, dc, {'Wg': u.T@dg, 'bg': dg.sum(0), 'Wn': v.T@dn, 'bn': dn.sum(0)}


def unroll(kind, x, h, c, p):
    outputs, caches = [], []
    for xt in x:
        h, c, cache = step(kind, xt, h, c, p)
        outputs.append(h)
        caches.append(cache)
    return torch.stack(outputs), c, caches


def bptt(kind, caches, p, dy, final_dc):
    dh = torch.zeros_like(dy[0])
    dc = final_dc
    dp = {k: torch.zeros_like(v) for k, v in p.items()}
    dx = []
    for t in reversed(range(len(caches))):
        xt, dh, dc, grads = step_backward(kind, caches[t], p, dh+dy[t], dc)
        dx.append(xt)
        for k in dp:
            dp[k] += grads[k]
    return torch.stack(list(reversed(dx))), dh, dc, dp


def check(device='cpu'):
    for kind in ['rnn', 'lstm', 'gru']:
        x, h, c = tensor((4, 2, 3), device, True), tensor((2, 5), device, True), tensor((2, 5), device, True)
        p = parameters(kind, 3, 5, device)
        out, cn, caches = unroll(kind, x, h, c, p)
        dy, dc = torch.randn_like(out), torch.randn_like(cn)
        loss = (out*dy).sum()+(cn*dc).sum()
        expected = torch.autograd.grad(loss, (x, h, c, *p.values()), allow_unused=True)
        dx, dh, dc0, dp = bptt(kind, caches, p, dy, dc)
        for a, b in zip((dx, dh, dc0, *dp.values()), expected):
            if b is not None:
                close(a, b)
    # Stock batching must agree with independent per-stock sequence evaluation.
    p = parameters('rnn', 3, 5, device)
    x, h, c = tensor((3, 2, 3), device), tensor((2, 5), device), tensor((2, 5), device)
    full = unroll('rnn', x, h, c, p)[0]
    split = torch.cat([unroll('rnn', x[:, i:i+1], h[i:i+1], c[i:i+1], p)[0] for i in range(2)], 1)
    close(full, split)


if __name__ == '__main__':
    main(check)
