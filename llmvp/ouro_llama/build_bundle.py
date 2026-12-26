#!/usr/bin/env python3
"""Build a llama.cpp tree and the ouro_llama shim into a backend bundle. 2026-12-01 (dev/llama_bindings/PLAN.md,
design 3).

A bundle is one directory, ~/llmvp_backends/<name>/, holding lib/ (the shim and that tree's libllama, libggml*,
libmtmd, each with RUNPATH $ORIGIN so the bundle never reaches back into a build directory) and manifest.json (the
tree, its commit and whether it was dirty, the patches, the CMake arguments, the compilers, the CUDA architectures,
and the capabilities the shim reports). LLMVP names a bundle in its config; ouro_llama loads only that directory.

Two ways to name the tree:
  --repo <git dir> --commit <rev>   a clean worktree at <trees-root>/<name> (created if absent), built here;
  --tree <dir> [--no-build-tree]    an existing tree (the MoE-streaming tree with its patches applied), built or
                                    taken as already built.

    cd llmvp && .venv/bin/python llmvp.py --build-bundle --name fork-b11372 \
        --repo ~/build/llama-cpp-python-040/vendor/llama.cpp --commit cb7934c52
    cd llmvp && .venv/bin/python llmvp.py --build-bundle --name moe-stream-ds41 --tree ~/build/moe_stream_ds41/llama.cpp \
        --no-build-tree --patches ../dev/moe_stream/ds41_port/stream_e5cd6e34b.patch

The default flags are the llama-cpp-python fork's (its CMakeLists forces shared libraries, common on, examples /
tests / server / curl off) plus mtmd from tools/, with gcc-13 as the host compiler (the fork's 0.4.2 wheel was built
with gcc 13.3) and sm_86 (both CUDA machines). An existing bundle of the same name is moved aside, never deleted.

A bundle for ANOTHER machine than the one that builds it (the 3060: Debian 13, glibc 2.41, a Ryzen, no compiler) needs
three things beside the defaults, each as a --cmake-arg (or in the cmake line of a tree built by hand):
  -DCMAKE_C_FLAGS and -DCMAKE_CXX_FLAGS "-fno-math-errno -include <llmvp>/ouro_llama/shim/glibc_compat.h", and
  -DCMAKE_CUDA_FLAGS=-Xcompiler=-fno-math-errno: no symbol newer than its glibc;
  -DGGML_NATIVE=OFF with -DGGML_SSE42, _AVX, _AVX2, _FMA, _F16C and _BMI2 =ON (since 2026-12-26): llama.cpp's default
  compiles the CPU library for the machine it is BUILT on, and the rig's processor has instructions (AVX-VNNI, GFNI)
  the Ryzen lacks. The Debian bundles before that day held them and ran only because every layer was on the card; the
  tree's own test binary died there with "Illegal instruction" (dev/llama_bindings/RESULTS.md, "One plain bundle").
Its attention gate takes a probe built here with the same C++ flags: llmvp.py --attention-gate --build-probe.

On macOS (the Mac's Metal bundles, 2026-12-01) the defaults follow the fork's Apple build instead: clang, no CUDA,
Metal with bf16 and the embedded Metal library, arm64, Accelerate BLAS (llama.cpp's Apple default); the libraries
are dylibs whose LC_RPATH becomes @loader_path, re-signed ad hoc (editing a Mach-O breaks its arm64 signature).

    cd llmvp && .venv/bin/python llmvp.py --build-bundle --name fork-b11372 \
        --repo ~/build/llama-cpp-python-042/vendor/llama.cpp --commit cb7934c52      # on the Mac

It was dev/llama_bindings/build_bundle.py until 2026-12-10; records written before then cite that path.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent  # llmvp/ouro_llama
MAC = sys.platform == "darwin"
SUFFIX = ".dylib" if MAC else ".so"
SHIM_SRC = HERE / "shim"
LIB_BASES = [
    "ggml-base",
    "ggml-cpu",
    "ggml-cuda",
    "ggml-metal",
    "ggml-blas",
    "ggml",
    "llama",
    "mtmd",
]

FORK_FLAGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DLLAMA_BUILD_COMMON=ON",
    "-DLLAMA_BUILD_TOOLS=ON",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
    "-DLLAMA_CURL=OFF",
    "-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON",
]
# the fork's CMakeLists on APPLE (llama-cpp-python 0.4.2): Metal, bf16, the embedded Metal library, host arch
MAC_FLAGS = [
    "-DGGML_METAL=ON",
    "-DGGML_METAL_USE_BF16=ON",
    "-DGGML_METAL_EMBED_LIBRARY=ON",
    "-DCMAKE_OSX_ARCHITECTURES=arm64",
]


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> str:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(
        [str(c) for c in cmd], cwd=cwd, env=env, text=True, capture_output=True
    )
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:] + r.stderr[-8000:])
        raise SystemExit(f"failed ({r.returncode}): {' '.join(str(c) for c in cmd)}")
    return r.stdout


def git(tree: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(tree), *args], text=True, capture_output=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def version(cmd: str) -> str:
    try:
        return subprocess.run(
            [cmd, "--version"], text=True, capture_output=True
        ).stdout.splitlines()[0]
    except (OSError, IndexError):
        return "absent"


def nvcc_version() -> str:
    try:
        out = (
            subprocess.run(["nvcc", "--version"], text=True, capture_output=True)
            .stdout.strip()
            .splitlines()
        )
        return out[-2] if len(out) >= 2 else "absent"
    except OSError:
        return "absent"


def copy_dylib(build_bin: Path, base: str, dest: Path) -> list[str]:
    """macOS: copy lib<base>.dylib's real file, recreate its install-name and dev links, replace the build tree's
    LC_RPATH entries with @loader_path, and re-sign ad hoc."""
    dev = build_bin / f"lib{base}.dylib"
    if not dev.exists():
        return []
    real = dev.resolve()
    out = dest / real.name
    shutil.copy2(real, out)
    os.chmod(out, 0o755)
    install = subprocess.run(
        ["otool", "-D", str(real)], text=True, capture_output=True
    ).stdout.splitlines()
    install_name = Path(install[1].strip()).name if len(install) > 1 else real.name
    lines = subprocess.run(
        ["otool", "-l", str(out)], text=True, capture_output=True
    ).stdout.splitlines()
    rpaths = [
        lines[i + 2].split()[1]
        for i, ln in enumerate(lines)
        if ln.strip() == "cmd LC_RPATH"
        and i + 2 < len(lines)
        and lines[i + 2].strip().startswith("path ")
    ]
    for rp in rpaths:
        run(["install_name_tool", "-delete_rpath", rp, str(out)])
    run(["install_name_tool", "-add_rpath", "@loader_path", str(out)])
    run(["codesign", "--force", "--sign", "-", str(out)])
    names = [real.name]
    for link in {install_name, dev.name} - {real.name, ""}:
        (dest / link).symlink_to(real.name)
        names.append(link)
    return names


def copy_lib(build_bin: Path, base: str, dest: Path) -> list[str]:
    """Copy lib<base>.so's real file into dest, recreate its soname and dev links, set RUNPATH $ORIGIN."""
    if MAC:
        return copy_dylib(build_bin, base, dest)
    dev = build_bin / f"lib{base}.so"
    if not dev.exists():
        return []
    real = dev.resolve()
    shutil.copy2(real, dest / real.name)
    os.chmod(dest / real.name, 0o755)
    soname = subprocess.run(
        ["patchelf", "--print-soname", str(real)], text=True, capture_output=True
    ).stdout.strip()
    run(["patchelf", "--set-rpath", "$ORIGIN", str(dest / real.name)])
    names = [real.name]
    for link in {soname, dev.name} - {real.name, ""}:
        (dest / link).symlink_to(real.name)
        names.append(link)
    return names


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--name", required=True)
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--tree", type=Path)
    ap.add_argument(
        "--no-build-tree",
        action="store_true",
        help="take --tree's build/ as already built",
    )
    ap.add_argument(
        "--build-dir", default="build", help="the tree's build directory name"
    )
    ap.add_argument(
        "--patches",
        nargs="*",
        default=[],
        help="patch scripts already applied to --tree (recorded)",
    )
    ap.add_argument(
        "--trees-root", type=Path, default=Path.home() / "build" / "ouro_trees"
    )
    ap.add_argument("--bundles-root", type=Path, default=Path.home() / "llmvp_backends")
    ap.add_argument(
        "--cuda-arch",
        default="" if MAC else "86-real",
        help="'' for a build without CUDA",
    )
    ap.add_argument("--cc", default="clang" if MAC else "gcc-13")
    ap.add_argument("--cxx", default="clang++" if MAC else "g++-13")
    ap.add_argument("--jobs", type=int, default=min(20, os.cpu_count() or 8))
    ap.add_argument(
        "--cmake-arg",
        action="append",
        default=[],
        help="extra -D arguments for the tree",
    )
    a = ap.parse_args()

    if a.tree is None and (a.repo is None or a.commit is None):
        raise SystemExit("give --tree, or --repo and --commit")
    if a.tree is None:
        tree = a.trees_root / a.name
        if not tree.exists():
            a.trees_root.mkdir(parents=True, exist_ok=True)
            run(["git", "-C", a.repo, "worktree", "add", "--detach", tree, a.commit])
        elif git(tree, "rev-parse", "HEAD") != git(a.repo, "rev-parse", a.commit):
            raise SystemExit(f"{tree} exists at another commit; pick another --name")
    else:
        tree = a.tree.resolve()
    build = tree / a.build_dir

    env = dict(os.environ)
    cmake_args = list(FORK_FLAGS) + [
        f"-DCMAKE_C_COMPILER={a.cc}",
        f"-DCMAKE_CXX_COMPILER={a.cxx}",
    ]
    if MAC:
        cmake_args += MAC_FLAGS
    if a.cuda_arch:
        cmake_args += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={a.cuda_arch}"]
    cmake_args += a.cmake_arg
    if not a.no_build_tree:
        run(["cmake", "-S", tree, "-B", build, "-G", "Ninja", *cmake_args], env=env)
        targets = ["llama", "ggml", "ggml-base", "ggml-cpu", "mtmd"] + (
            ["ggml-cuda"] if a.cuda_arch else []
        )
        targets += ["ggml-metal", "ggml-blas"] if MAC else []
        run(
            ["cmake", "--build", build, "-j", str(a.jobs), "--target", *targets],
            env=env,
        )
    build_bin = build / "bin"

    describe = git(tree, "describe", "--tags", "--always") or "unknown"
    commit = git(tree, "rev-parse", "HEAD") or "unknown"
    dirty = git(tree, "status", "--porcelain", "--untracked-files=no")

    shim_build = tree / f"{a.build_dir}-ouro"
    run(
        [
            "cmake",
            "-S",
            SHIM_SRC,
            "-B",
            shim_build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CXX_COMPILER={a.cxx}",
            f"-DLLAMA_SRC={tree}",
            f"-DLLAMA_BUILD_DIR={build}",
            f"-DOURO_TREE_DESC={describe}{'-dirty' if dirty else ''}",
            f"-DOURO_TREE_COMMIT={commit}",
        ],
        env=env,
    )
    run(["cmake", "--build", shim_build, "-j", str(a.jobs)], env=env)

    final = a.bundles_root / a.name
    staging = a.bundles_root / f".{a.name}.staging"
    if staging.exists():
        shutil.move(
            str(staging),
            str(
                a.bundles_root / f".{a.name}.staging-{dt.datetime.now():%Y%m%d_%H%M%S}"
            ),
        )
    (staging / "lib").mkdir(parents=True)
    libs: list[str] = []
    for base in LIB_BASES:
        libs += copy_lib(build_bin, base, staging / "lib")
    shim = shim_build / f"libouro_llama{SUFFIX}"
    shutil.copy2(shim, staging / "lib" / shim.name)
    libs.append(shim.name)

    # the shim's own report of what this tree can do, loaded from the staged bundle alone
    for base in [
        "ggml-base",
        "ggml-cpu",
        "ggml-blas",
        "ggml-cuda",
        "ggml-metal",
        "ggml",
        "llama",
    ]:
        p = staging / "lib" / f"lib{base}{SUFFIX}"
        if p.exists():
            ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(str(staging / "lib" / shim.name))
    lib.ouro_build_info.restype = ctypes.c_char_p
    lib.ouro_caps.restype = ctypes.c_uint64
    info = json.loads(lib.ouro_build_info().decode())

    manifest = {
        "name": a.name,
        "built": dt.datetime.now().isoformat(timespec="seconds"),
        "tree": str(tree),
        "describe": describe,
        "commit": commit,
        "dirty": bool(dirty),
        "dirty_files": dirty.splitlines(),
        "patches": [str(Path(p)) for p in a.patches],
        "cmake_args": cmake_args if not a.no_build_tree else "taken as built",
        "compilers": {
            "cc": version(a.cc),
            "cxx": version(a.cxx),
            "nvcc": nvcc_version(),
        },
        "cuda_arch": a.cuda_arch,
        "platform": sys.platform,
        "shim": info,
        "libs": sorted(libs),
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if final.exists():
        aside = a.bundles_root / f"{a.name}.old-{dt.datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(str(final), str(aside))
        print(f"moved the old bundle aside to {aside}")
    shutil.move(str(staging), str(final))
    print(json.dumps(manifest, indent=2))
    print(f"bundle ready: {final}")


if __name__ == "__main__":
    main()
