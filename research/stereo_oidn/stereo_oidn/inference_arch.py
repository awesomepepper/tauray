"""Explicit architecture selection for locally rebuilt inference libraries.

Selecting an architecture permits acceptance testing; it does not certify quality.
Historical SM86 behavior remains the default. SM89 requires a matching build
receipt and library digest so an old copied binary cannot silently be selected.
"""
import hashlib
import json
import os
from pathlib import Path

import torch


def check_library(library):
    selected = os.environ.get('SCF_CUDA_ARCH', '86')
    if selected not in ('86', '89'):
        raise ValueError('SCF_CUDA_ARCH must be 86 or 89')
    actual = torch.cuda.get_device_capability()
    if actual != (int(selected[0]), int(selected[1])):
        raise ValueError(f'Selected SM{selected}, current GPU capability is {actual}')
    path = Path(library).resolve(strict=True)
    if selected == '89':
        receipt = json.loads(path.with_suffix(path.suffix + '.json').read_text())
        if receipt.get('cuda_arch') != selected:
            raise ValueError(f'Missing matching SM{selected} build receipt: {path}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt['library_sha256']:
            raise ValueError(f'Native library differs from its build receipt: {path}')
    return path
