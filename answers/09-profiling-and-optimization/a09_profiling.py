"""09: cost accounting, explicitly synchronized optional measurement."""
import sys
from pathlib import Path
_answer_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_answer_root))
for _lesson_dir in sorted(_answer_root.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import torch
from common import main
from a02_execution import measure, resident_and_roundtrip


def gemm_cost(m, n, k, element_bytes=4):
    return {'flops': 2*m*n*k, 'minimum_bytes': (m*k+k*n+m*n)*element_bytes}


def roofline_lower_bound(flops, bytes_moved, peak_flops_per_second, bandwidth_bytes_per_second):
    return max(flops/peak_flops_per_second, bytes_moved/bandwidth_bytes_per_second)


def amdahl(fraction, speedup):
    return 1/(1-fraction+fraction/speedup)


def memory_snapshot(device):
    if device == 'mps':
        return {'tensor_bytes': torch.mps.current_allocated_memory(),
                'driver_bytes': torch.mps.driver_allocated_memory(),
                'note': 'snapshots, NOT measured peak; driver bytes include non-tensor allocations'}
    return {'note': 'CPU tensor logical bytes must be counted separately from process RSS'}


def benchmark(device, elements):
    """Explicit opt-in only, after predictions. No profiler overhead included."""
    x = torch.linspace(-1, 1, elements)
    resident, roundtrip = resident_and_roundtrip(x, device)
    return {'elements': elements, 'dtype': 'float32', 'device': device,
            'resident': measure(resident, device), 'roundtrip': measure(roundtrip, device),
            'memory': memory_snapshot(device)}


def check(device='cpu'):
    cost = gemm_cost(2, 4, 3)
    assert cost == {'flops': 48, 'minimum_bytes': 104}
    assert abs(amdahl(.5, 2)-4/3) < 1e-12
    assert roofline_lower_bound(1e9, 1e8, 1e12, 1e10) == .01


if __name__ == '__main__':
    main(check)
