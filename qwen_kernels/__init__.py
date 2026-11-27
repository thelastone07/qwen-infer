import os
from pathlib import Path
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")

_csrc = Path(__file__).parent / "csrc"
_build = Path(__file__).parent / "build"
_build.mkdir(exist_ok=True)

ops = load(
    name="qwen_kernels_ext",
    sources=[str(p) for p in sorted(_csrc.glob("*.cu")) + sorted(_csrc.glob("*.cpp"))],
    extra_cuda_cflags=["-O3"],
    build_directory=str(_build),
    verbose=True,
)
