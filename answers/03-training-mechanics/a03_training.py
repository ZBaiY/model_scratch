"""03: updates, accumulation, batching and explicit activation recomputation."""
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, tensor, main


@torch.no_grad()
def sgd(params, grads, lr, momentum=0., state=None):
    state = [torch.zeros_like(p) for p in params] if state is None else state
    for p, g, velocity in zip(params, grads, state):
        velocity.mul_(momentum).add_(g)
        p.add_(velocity, alpha=-lr)
    return state


@torch.no_grad()
def adam(params, grads, lr, state=None, betas=(.9, .999), eps=1e-8):
    if state is None:
        state = {'step': 0, 'm': [torch.zeros_like(p) for p in params],
                 'v': [torch.zeros_like(p) for p in params]}
    state['step'] += 1
    b1, b2 = betas
    for p, g, m, v in zip(params, grads, state['m'], state['v']):
        m.mul_(b1).add_(g, alpha=1-b1)
        v.mul_(b2).addcmul_(g, g, value=1-b2)
        mh, vh = m / (1-b1**state['step']), v / (1-b2**state['step'])
        p.addcdiv_(mh, vh.sqrt() + eps, value=-lr)
    return state


def batches(x, y, size):
    for start in range(0, len(x), size):
        yield x[start:start+size], y[start:start+size]


def accumulated_mse_gradient(x, y, w, microbatch):
    """Scalar prediction, separable MSE; weight by TOTAL sample count."""
    w = w.detach().clone().requires_grad_()
    for xb, yb in batches(x, y, microbatch):
        # PyTorch 2.3 MPSGraph mishandles some offset views in small matmul.
        # Materialize explicitly; this correctness path includes extra copies.
        if x.device.type == 'mps':
            xb, yb = xb.clone(), yb.clone()
        loss = ((xb @ w - yb) ** 2).sum() / len(x)
        loss.backward()
    return w.grad


def train_linear(x, y, epochs=20, lr=.1, microbatch=4):
    """One update per full dataset/epoch, explicit accumulation + manual SGD.

    This targets separable scalar MSE, NOT cross-sectional IC/ranking objectives.
    Loss values are correctness observations; no performance measurement here.
    """
    w = x.new_zeros((x.shape[1], 1))
    losses = []
    for _ in range(epochs):
        gradient = accumulated_mse_gradient(x, y, w, microbatch)
        sgd([w], [gradient], lr)
        losses.append(float(((x @ w-y)**2).mean().cpu()))
    return w, losses


class RecomputeTanh(torch.autograd.Function):
    """Minimal deterministic checkpoint: save x/w, recompute tanh, manual VJP.

    Only first derivatives; inputs must not be modified between forward/backward.
    This is not a general checkpoint engine or a stochastic/stateful layer wrapper.
    """
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return torch.tanh(x @ w)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        hidden = torch.tanh(x @ w)
        dz = dy * (1-hidden * hidden)
        return dz @ w.T, x.T @ dz


def check(device='cpu'):
    for kind in ['sgd', 'adam']:
        p = tensor((3, 2), device)
        ref = p.detach().clone().requires_grad_()
        opt = (torch.optim.SGD([ref], lr=.01, momentum=.8) if kind == 'sgd'
               else torch.optim.Adam([ref], lr=.01))
        state = None
        for _ in range(4):
            g = tensor(p.shape, device)
            if kind == 'sgd':
                state = sgd([p], [g], .01, momentum=.8, state=state)
            else:
                state = adam([p], [g], .01, state=state)
            ref.grad = g.clone()
            opt.step()
            close(p, ref)
    x, y, w = tensor((11, 3), device), tensor((11, 1), device), tensor((3, 1), device, True)
    expected = torch.autograd.grad(((x @ w-y)**2).mean(), w)[0]
    for size in [1, 4, 11]:
        close(accumulated_mse_gradient(x, y, w, size), expected)
    _, losses = train_linear(x, x @ w.detach(), epochs=5)
    assert losses[-1] < losses[0]
    xx, ww = x.detach().requires_grad_(), tensor((3, 4), device, True)
    out = RecomputeTanh.apply(xx, ww)
    ref = torch.tanh(xx @ ww)
    dy = torch.randn_like(out)
    close(out, ref)
    for a, b in zip(torch.autograd.grad(out, (xx, ww), dy),
                    torch.autograd.grad(ref, (xx, ww), dy)):
        close(a, b)


if __name__ == '__main__':
    main(check)
