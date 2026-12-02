from __future__ import annotations

import sys
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parent
DET2D_SRC = REPO_ROOT / "2ddet" / "src"
if str(DET2D_SRC) not in sys.path:
    sys.path.insert(0, str(DET2D_SRC))
import _init_paths  # noqa: F401

from models.networks.DCNv2.dcn_v2 import DCN, DCN_BACKEND  # noqa: E402


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the DCN backend check.")
    device = torch.device("cuda:0")
    module = DCN(8, 8, kernel_size=(3, 3), stride=1, padding=1, dilation=1, deformable_groups=1).to(device)
    x = torch.randn(2, 8, 16, 16, device=device)
    with torch.no_grad():
        y = module(x)
    print("DCN backend:", DCN_BACKEND)
    print("input shape:", tuple(x.shape))
    print("output shape:", tuple(y.shape))
    print("output dtype:", y.dtype)


if __name__ == "__main__":
    main()
