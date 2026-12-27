import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BASES = ROOT / "bases"

prefix = Path(sys.prefix)
binary = prefix / "bin"
if (binary / "x86_64-conda-linux-gnu-gcc").is_file() and (binary / "nvcc").is_file():
    os.environ["CUDA_HOME"] = str(prefix)
    os.environ["CUDA_INC_PATH"] = str(prefix / "targets" / "x86_64-linux" / "include")
    os.environ["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
    os.environ["CC"] = str(binary / "x86_64-conda-linux-gnu-gcc")
    os.environ["CXX"] = str(binary / "x86_64-conda-linux-gnu-g++")
os.environ.pop("TORCH_CUDA_ARCH_LIST", None)

import torch
from setuptools import find_packages, setup
from torch.utils import cpp_extension
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

if torch.cuda.device_count() == 0:
    raise SystemExit("painters/cuda: no visible GPU. The kernels are compiled for the GPUs of this machine, so one "
                     "must be visible while the environment is created (see nvidia-smi and CUDA_VISIBLE_DEVICES).")

# at most one job per 1.5 GiB of free memory
free_kib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
os.environ.setdefault("MAX_JOBS", str(max(1, min(len(os.sched_getaffinity(0)), free_kib // (3 * 2**19)))))


# one Ninja run for all extensions instead of one for each
class OneNinjaRun(BuildExtension):
    def build_extensions(self):
        # Ninja sees changed headers, setuptools does not
        self.force = self.compiler.force = True
        parts, links = [], []
        run_ninja, link = cpp_extension._run_ninja_build, self.compiler.link_shared_object

        def collect(directory, verbose, error_prefix):
            part = Path(directory, f"{len(parts)}.ninja")
            Path(directory, "build.ninja").replace(part)
            parts.append(part)

        cpp_extension._run_ninja_build = collect
        self.compiler.link_shared_object = lambda *args, **options: links.append((args, options))
        super().build_extensions()
        root = parts[0].parent
        (root / "build.ninja").write_text("".join(f"subninja {part.name}\n" for part in parts))
        run_ninja(str(root), True, "Error compiling objects for extension")
        for args, options in links:
            link(*args, **options)


RASTERIZERS = {
    "MipSplatting": ("MipSplatting/submodules/diff-gaussian-rasterization", "diff_gaussian_rasterization"),
    "GaussianSplatting": ("GaussianSplatting/submodules/diff-gaussian-rasterization", "diff_gaussian_rasterization"),
    "StudentSplattingScooping": ("StudentSplattingScooping/submodules/diff-t-rasterization", "diff_t_rasterization"),
    "MCMC3DGS": ("MCMC3DGS/submodules/diff-gaussian-rasterization", "diff_gaussian_rasterization"),
    "ResGS": ("ResGS/submodules/diff-gaussian-rasterization-abs", "diff_gaussian_rasterization_abs"),
    "IBGS": ("IBGS/submodules/diff-plane-rasterization", "diff_plane_rasterization"),
    "residual": ("ScaffoldGS/submodules/diff-gaussian-rasterization", "diff_gaussian_rasterization"),
}
GSPLATS = {"DBS": "DBS/submodules/gsplat", "AuGS": "AuGS/submodules/gsplat/gsplat"}
AUGS_2D = BASES / "AuGS/diff-gaussian-2d-rasterization"
SIMPLE_KNN = BASES / "MipSplatting/submodules/simple-knn"
FUSED_SSIM = HERE / "third_party/fused-ssim"


def extension(name, sources, clone=ROOT, cxx=(), nvcc=()):
    return CUDAExtension(
        name=name,
        # absolute, or the objects land beside the sources
        sources=[str(path) for path in sources],
        # torch_lite first: its <torch/extension.h> replaces torch's
        include_dirs=[str(path) for path in (HERE / "torch_lite", clone, ROOT, HERE, HERE / "third_party/glm")],
        extra_compile_args={"cxx": list(cxx), "nvcc": list(nvcc)})


def ours(name):
    folder = ROOT / "painters" / ("residual" if name == "residual" else f"methods/{name}") / "cuda"
    return [*sorted(folder.glob("*.cu")), folder / "ext.cpp"]


extensions = [
    extension("fused_ssim_cuda", [FUSED_SSIM / "ssim.cu", FUSED_SSIM / "ext.cpp"]),
    # simple_knn.cu uses FLT_MAX without <cfloat>
    extension("simple_knn._C", [SIMPLE_KNN / name for name in ("spatial.cu", "simple_knn.cu", "ext.cpp")],
              nvcc=["-include", "cfloat"]),
    extension("painters_kernels.AuGS2D._C", [*sorted(AUGS_2D.rglob("*.cu")), AUGS_2D / "ext.cpp"]),
]
folders = {"fused_ssim": FUSED_SSIM / "fused_ssim",
           "painters_kernels.AuGS2D": AUGS_2D / "diff_gaussian_2d_rasterization"}
for name, (upstream, package) in RASTERIZERS.items():
    extensions.append(extension(f"painters_kernels.{name}._C", ours(name), BASES / upstream))
    folders[f"painters_kernels.{name}"] = BASES / upstream / package
for name, upstream in GSPLATS.items():
    # only the upstream kernels that a base calls and ours do not replace, with upstream's flags
    csrc = BASES / upstream / "cuda/csrc"
    called = [*sorted(csrc.glob("compute_s?_?wd.cu")), *sorted(csrc.glob("fully_fused_projection_?wd.cu"))]
    extensions.append(extension(
        f"painters_kernels.{name}.cuda._backend", [*called, *ours(name)], BASES / name, cxx=["-O3"],
        nvcc=["-O3", "--use_fast_math", "--expt-relaxed-constexpr", "-diag-suppress", "20012,186"]))
    folders[f"painters_kernels.{name}"] = BASES / upstream

setup(
    name="painters_kernels",
    packages=[*folders, *(f"painters_kernels.{name}.{package}" for name, upstream in GSPLATS.items()
                          for package in find_packages(BASES / upstream))],
    package_dir={name: os.path.relpath(path, HERE) for name, path in folders.items()},
    ext_modules=extensions,
    cmdclass={"build_ext": OneNinjaRun},
)
