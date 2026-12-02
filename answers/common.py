"""Small reference-only utilities; no learner code is imported or modified."""
import torch


def close(actual, expected, *, atol=3e-5, rtol=3e-5):
    torch.testing.assert_close(actual.detach().cpu(), expected.detach().cpu(),
                               atol=atol, rtol=rtol, check_dtype=False)


def tensor(shape, device='cpu', grad=False):
    # Generate on CPU so CPU/MPS checks use identical inputs.
    return (torch.randn(shape, dtype=torch.float32) * .2).to(device).requires_grad_(grad)


def synchronize(device):
    if str(device).startswith('mps'):
        torch.mps.synchronize()
    elif str(device).startswith('cuda'):
        torch.cuda.synchronize()


def check_grad(fn, manual, inputs):
    xs = [x.detach().clone().requires_grad_() for x in inputs]
    y = fn(*xs)
    upstream = torch.randn_like(y)
    expected = torch.autograd.grad(y, xs, upstream)
    got = manual(*[x.detach() for x in xs], upstream)
    for a, b in zip(got, expected):
        close(a, b)


def main(check):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    args = parser.parse_args()
    torch.manual_seed(7)
    check(args.device)
    synchronize(args.device)
    print(f'PASS {check.__module__} {args.device}')
