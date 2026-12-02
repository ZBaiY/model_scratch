"""02: correct timing boundaries. check() does correctness only, no benchmark."""
import statistics
import time
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import close, main, synchronize


def workload(x):
    return torch.relu(x * 1.5 + .25)


def measure(fn, device, warmup=5, repeats=20):
    """Synchronized wall latency, including Python dispatch/output allocation.

    Excludes initial input construction and warmup. This is NOT kernel-only time.
    Invoke only after writing predictions and specifying fn's transfer boundary.
    """
    for _ in range(warmup):
        fn()
    synchronize(device)
    samples = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        result = fn()
        synchronize(device)
        samples.append(time.perf_counter() - start)
        del result
    return {'median_seconds': statistics.median(samples), 'samples_seconds': samples,
            'warmup': warmup, 'repeats': repeats, 'boundary': 'synchronized wall'}


def resident_and_roundtrip(cpu_input, device):
    resident = cpu_input.to(device)
    # The second callable includes device conversion and a CPU result readback.
    return (lambda: workload(resident),
            lambda: workload(cpu_input.to(device)).cpu())


def check(device='cpu'):
    x = torch.linspace(-1, 1, 1031)
    resident, roundtrip = resident_and_roundtrip(x, device)
    ref = torch.tensor([max(float(v) * 1.5 + .25, 0) for v in x])
    close(resident(), ref)
    close(roundtrip(), ref)


if __name__ == '__main__':
    main(check)
