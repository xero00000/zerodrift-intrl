#!/usr/bin/env python3
"""
Portable build script for s4_mma_ext (multi-architecture sm_75 + sm_80 + sm_86 fatbin).

Compiles native PTX s4.s4 Tensor Core MMA & zero-SFU deterministic integer CUDA kernels
with nvcc and links the PyTorch pybind11 wrapper cleanly into s4_mma_ext*.so.

Environment overrides:
  CUDA_HOME / CUDA_PATH  Path to CUDA toolkit root (auto-detected via nvcc / torch / /usr/local/cuda)
  CUDAHOSTCXX            Host C++ compiler passed to nvcc -ccbin (defaults to CUDA_HOME/bin/g++ or system g++)
  CXX                    Host C++ compiler for PyTorch extension ABI (defaults to g++)
  ZERODRIFT_CUDA_ARCHS   Comma-separated SM arch list (default: "75,80,86")
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

import torch
from torch.utils import cpp_extension


ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
BUILD = ROOT / "build"
BUILD.mkdir(exist_ok=True)


def detect_cuda_home() -> Path:
    candidates = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin:
        candidates.append(Path(nvcc_bin).resolve().parent.parent)
    if getattr(cpp_extension, "CUDA_HOME", None):
        candidates.append(Path(cpp_extension.CUDA_HOME))
    candidates.append(Path("/usr/local/cuda"))

    for cand in candidates:
        if (cand / "bin" / "nvcc").is_file():
            return cand
    raise RuntimeError(
        "Could not locate nvcc. Please set CUDA_HOME=/path/to/cuda-toolkit "
        "(e.g. export CUDA_HOME=/usr/local/cuda) and re-run python3 build.py."
    )


def pick_existing_dir(paths: list[Path]) -> Path:
    for p in paths:
        if p.is_dir():
            return p
    return paths[0]


def detect_nvcc_ccbin(cuda_home: Path) -> str:
    for env_key in ("CUDAHOSTCXX", "NVCC_CCBIN"):
        val = os.environ.get(env_key)
        if val:
            return val
    bundled = cuda_home / "bin" / "g++"
    if bundled.is_file():
        return str(bundled)
    for name in ("g++-12", "g++-13", "g++-11", "g++"):
        found = shutil.which(name)
        if found:
            return found
    return "/usr/bin/g++"


def run(cmd: list[str]) -> None:
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    cuda_home = detect_cuda_home()
    nvcc = str(cuda_home / "bin" / "nvcc")
    nvcc_ccbin = detect_nvcc_ccbin(cuda_home)
    cuda_inc = pick_existing_dir([
        cuda_home / "targets" / "x86_64-linux" / "include",
        cuda_home / "include",
    ])
    cuda_lib = pick_existing_dir([
        cuda_home / "targets" / "x86_64-linux" / "lib",
        cuda_home / "lib64",
        cuda_home / "lib",
    ])
    host_cxx = os.environ.get("CXX") or shutil.which("g++") or "/usr/bin/g++"

    archs_raw = os.environ.get("ZERODRIFT_CUDA_ARCHS", "75,80,86")
    archs = [a.strip() for a in archs_raw.split(",") if a.strip()]
    gencode_flags: list[str] = []
    for a in archs:
        gencode_flags.extend(["-gencode", f"arch=compute_{a},code=sm_{a}"])

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_so = ROOT / f"s4_mma_ext{ext_suffix}"

    cu_files = [
        CSRC / "s4_mma_gemm.cu",
        CSRC / "s4_ops_kernels.cu",
    ]
    objs: list[Path] = []

    nvcc_base = [
        nvcc,
        "-ccbin", nvcc_ccbin,
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "-Xcompiler", "-fPIC",
        "-Xptxas", "-v",
        *gencode_flags,
        f"-I{CSRC}",
        f"-I{cuda_inc}",
    ]

    for cu in cu_files:
        obj = BUILD / (cu.stem + ".cu.o")
        run(nvcc_base + ["-c", str(cu), "-o", str(obj)])
        objs.append(obj)

    torch_inc = cpp_extension.include_paths()
    py_inc = sysconfig.get_path("include")
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"

    cpp_obj = BUILD / "s4_mma_ext.cpp.o"
    cxx_cmd = [
        host_cxx,
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-DTORCH_EXTENSION_NAME=s4_mma_ext",
        abi_flag,
        f"-I{CSRC}",
        f"-I{cuda_inc}",
        f"-I{py_inc}",
        *[f"-I{p}" for p in torch_inc],
        "-c", str(CSRC / "s4_mma_ext.cpp"),
        "-o", str(cpp_obj),
    ]
    run(cxx_cmd)
    objs.append(cpp_obj)

    link_cmd = [
        host_cxx,
        "-shared",
        "-o", str(out_so),
        *[str(o) for o in objs],
        f"-L{torch_lib}",
        f"-Wl,-rpath,{torch_lib}",
        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-ltorch_python",
        f"-L{cuda_lib}",
        f"-Wl,-rpath,{cuda_lib}",
        "-lcudart",
    ]
    run(link_cmd)

    print(f"\n[OK] Built multi-arch (sm_{'/sm_'.join(archs)}) extension: {out_so}")


if __name__ == "__main__":
    main()
