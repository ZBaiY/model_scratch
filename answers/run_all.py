"""Run small numerical references; never benchmarks or CUDA."""
import sys
from pathlib import Path
for _lesson_dir in sorted(Path(__file__).parent.glob("0*")):
    if _lesson_dir.is_dir():
        sys.path.insert(0, str(_lesson_dir))

import argparse
import importlib
import json
import platform
import torch
from common import synchronize

MODULES = ['a01_tensor_memory', 'a02_execution', 'a03_training', 'a04_trees',
           'a05_neural_network', 'a06_sequences', 'a07_graphs', 'a08_attention', 'a09_profiling']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    args = parser.parse_args()
    print(json.dumps({'platform': platform.platform(), 'torch': torch.__version__,
                      'device': args.device, 'mode': 'numerical correctness only'}))
    for name in MODULES:
        torch.manual_seed(7)
        importlib.import_module(name).check(args.device)
        synchronize(args.device)
        print(f'PASS {name} ({"CPU tree algorithm" if name == "a04_trees" else args.device})', flush=True)
