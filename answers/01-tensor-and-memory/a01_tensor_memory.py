"""01: storage interpretation and basic cross-sectional data operations."""
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, main


def storage_index(index, strides, offset=0):
    return offset + sum(i * s for i, s in zip(index, strides))


def standardize(x, eps=1e-5):
    """x: [date, stock, factor], finite values; population variance over stocks."""
    centered = x - x.mean(dim=1, keepdim=True)
    return centered / torch.sqrt((centered * centered).mean(dim=1, keepdim=True) + eps)


def check(device='cpu'):
    x = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 4)
    y = x.transpose(1, 2)[:, 1:, :]
    flat = x.reshape(-1)
    for t in range(2):
        for f in range(3):
            for s in range(3):
                pos = storage_index((t, f, s), y.stride(), y.storage_offset())
                close(y[t, f, s], flat[pos])
    assert not y.is_contiguous()
    copied = y.contiguous()
    close(y, copied)
    assert copied.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    sliced, selected = x[:, :2], x[:, [0, 1]]
    assert sliced.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert selected.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    z = standardize(x)
    close(z.mean(1), torch.zeros((2, 4), device=device))
    # Independent small loop reference, not the vectorized production expression.
    ref = torch.empty_like(x)
    for t in range(2):
        for f in range(4):
            vals = [float(x[t, s, f].cpu()) for s in range(3)]
            mu = sum(vals) / 3
            var = sum((v - mu) ** 2 for v in vals) / 3
            for s, value in enumerate(vals):
                ref[t, s, f] = (value - mu) / (var + 1e-5) ** .5
    close(z, ref)


if __name__ == '__main__':
    main(check)
