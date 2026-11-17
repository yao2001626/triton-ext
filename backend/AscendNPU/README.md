# Ascend NPU Backend for Triton

Experimental out-of-tree Ascend A5 pure-SIMT backend for upstream Triton 3.9.0.
It compiles TTIR through CANN's `bishengir-compile` and launches kernels through
CANN and torch-npu. The compiler and runtime are ported from
[Triton-Ascend](https://github.com/triton-lang/triton-ascend).

## Build and test

This example uses the prebuilt Triton 3.9.0 wheel in a Python 3.11 environment
on Ubuntu x86-64. Run the commands from the repository root with a C++20
compiler available. Other Triton versions require separate verification.

The native module uses Triton's nanobind 2.10.2 types and links against the
wheel's `libtriton.so`. Its LLVM/MLIR headers must match
[`cmake/llvm-info.json` from Triton v3.9.0](https://github.com/triton-lang/triton/blob/v3.9.0/cmake/llvm-info.json),
which pins revision `b010a18d2b648cab83c83967ff26b8fde11acdc6`, build 1.

```bash
python -m pip install 'triton==3.9.0' 'nanobind==2.10.2' 'scikit-build-core>=0.10' 'cmake>=3.26' ninja pytest

llvm_package=llvm-b010a18d-ubuntu-x64-1
mkdir -p "$HOME/llvm-packages"
curl -fL "https://oaitriton.blob.core.windows.net/public/llvm-builds/$llvm_package.tar.gz" |
    tar -xz -C "$HOME/llvm-packages" "$llvm_package/include"
export LLVM_INSTALL_DIR="$HOME/llvm-packages/$llvm_package"

export WHEEL_DIR="$HOME/ascendnpu-build/triton-3.9.0-py311"
make -C backend/AscendNPU build
make -C backend/AscendNPU install
make -C backend/AscendNPU test
```

The smoke tests compile Triton and Gluon vector-add kernels through
`triton.compile()`. A recording executable checks the IR and command line at the
BiShengIR handoff. The tests run on the CPU.

## Run the examples

Run these commands from the repository root in the Python environment containing
the backend wheel. Both workflows were verified with Triton 3.9.0, PyTorch
2.10.0+cpu, torch-npu 2.10.0.post2, and matching CANN 9.3.0 Toolkit and
Ascend950 ops packages from weekly build `20261118.01`. Install PyYAML in this
environment for torch-npu.

Download both installers for the Linux host architecture reported by `uname -m`.
For other releases, use
[Huawei's CANN download page](https://www.hiascend.com/cann/download).

| Host CPU          | CANN Toolkit           | Ascend 950 ops     |
| ----------------- | ---------------------- | ------------------ |
| `x86_64` (tested) | [Toolkit][toolkit-x86] | [950 ops][ops-x86] |
| `aarch64`         | [Toolkit][toolkit-arm] | [950 ops][ops-arm] |

```bash
source /path/to/cann/set_env.sh
export TRITON_DEFAULT_BACKEND=ascend_a5
```

### Run on Ascend hardware

Use `npu-smi info` to select an available physical NPU. Replace `0` below with
its ID. The backend uses the architecture reported by that device.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
python backend/AscendNPU/examples/01-vector-add.py
python backend/AscendNPU/examples/02-fused-softmax.py
```

### Run with the CANN simulator

On a CPU-only host, install the `cannsim` wheel from the same CANN Toolkit. Put
the active Python environment's scripts first on `PATH` so `npusim` and the
examples use the same interpreter.

```bash
python -m pip install --force-reinstall "$ASCEND_HOME_PATH"/tools/simulator/bin/cannsim-*.whl
export PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("scripts"))'):$PATH"

npusim record "python backend/AscendNPU/examples/01-vector-add.py" -s Ascend950 -o ./sim-output
npusim record "python backend/AscendNPU/examples/02-fused-softmax.py" -s Ascend950 -o ./sim-output
```

These commands simulate the full programs, including PyTorch's input generation
and reference operations. Each successful run prints `Simulation SUCCESS` and
writes its records under `./sim-output/npusim_*/record/`.

## Custom AscendNPU-IR toolchain

Source the compatible CANN environment, then select a complete AscendNPU-IR
installation:

```bash
source /path/to/cann/set_env.sh
export TRITON_NPU_COMPILER_PATH=/path/to/ascendnpu-ir
```

The installation must contain `bin/bishengir-compile`, `bin/bishengir-opt`, and
its bitcode in `lib/*.bc`. Keep any accompanying IR tools and shared libraries
in the same installation. A `bin` directory is also accepted.
`BISHENGIR_COMPILE=/path/to/ascendnpu-ir/bin/bishengir-compile` selects the same
bundle; it no longer permits a standalone copied executable. If both variables
are set, they must select the same bundle.

## Gluon input

Triton 3.9.0 emits `glir` for an `@gluon.jit` kernel. The backend exposes that
module unchanged as the `glir` stage. The `ttgir` stage preserves explicit
layouts and resolves `AutoLayout` and `CoalescedLayout` with upstream Gluon
passes. The backend then passes `kernel.ttgir.mlir` to `bishengir-compile` with
`--triton-input-kind=ttgir`. Ordinary `@triton.jit` kernels continue to use the
compiler's default TTIR input.

[ops-arm]: https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261118000325901/Ascend-cann-950-ops_9.3.0~weekly.20261118.01_linux-aarch64.run
[ops-x86]: https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261118000325901/Ascend-cann-950-ops_9.3.0~weekly.20261118.01_linux-x86_64.run
[toolkit-arm]: https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261118000325901/Ascend-cann-toolkit_9.3.0~weekly.20261118.01_linux-aarch64.run
[toolkit-x86]: https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261118000325901/Ascend-cann-toolkit_9.3.0~weekly.20261118.01_linux-x86_64.run
