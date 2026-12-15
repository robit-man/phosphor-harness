"""Discover the installed Jetson driver and choose a compatible voice runtime."""

import argparse
import ctypes
from dataclasses import dataclass
import platform
import re
import sys


@dataclass(frozen=True)
class GPU:
    driver: int
    major: int
    minor: int
    integrated: bool


@dataclass(frozen=True)
class Runtime:
    source: str
    wheel: str = "-"


VENDOR_WHEELS = {
    "v60": "torch-2.4.0a0+07cecf4168.nv24.05.14710581-cp310-cp310-linux_aarch64.whl",
    "v61": "torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl",
}
ORIN_CUDA_132_TORCH = "2.13.0+cu132"


def cuda_gpu():
    cuda = ctypes.CDLL("libcuda.so.1")

    def call(name, *args):
        result = getattr(cuda, name)(*args)
        if result:
            raise RuntimeError(f"CUDA driver call {name} returned error {result}")

    def get(name, *args):
        result = ctypes.c_int()
        call(name, ctypes.byref(result), *args)
        return result.value

    call("cuInit", 0)
    driver = get("cuDriverGetVersion")
    for index in range(get("cuDeviceGetCount")):
        device = get("cuDeviceGet", index)
        if get("cuDeviceGetAttribute", 18, device):  # CU_DEVICE_ATTRIBUTE_INTEGRATED
            major = get("cuDeviceGetAttribute", 75, device)  # COMPUTE_CAPABILITY_MAJOR
            minor = get("cuDeviceGetAttribute", 76, device)  # COMPUTE_CAPABILITY_MINOR
            return index, GPU(driver, major, minor, True)
    raise RuntimeError("no integrated CUDA device is visible")


def select_runtime(l4t, gpu, python_version, libc):
    if not gpu.integrated or gpu.major < 8:
        raise ValueError("this model needs a Jetson integrated GPU with compute capability 8.0 or newer")
    version = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", l4t)
    branch, minor = map(int, version.groups()) if version else (0, 0)
    portable_wheel = (3, 10) <= python_version <= (3, 12) and libc >= (2, 28)
    # These NVIDIA builds have a Python 3.10 ABI and target the Orin CUDA 12 stack.
    if branch == 36 and minor >= 3 and gpu.driver >= 12020 and (gpu.major, gpu.minor) == (8, 7) and python_version == (3, 10):
        source = "v60" if minor == 3 else "v61"
        return Runtime(source, VENDOR_WHEELS[source])
    if (gpu.major, gpu.minor) == (8, 7) and gpu.driver >= 13000:
        # The portable cu130 torch build excludes Orin even though CUDA discovery succeeds.
        if gpu.driver >= 13020 and portable_wheel:
            return Runtime("cu132", ORIN_CUDA_132_TORCH)
        return Runtime("system")
    if gpu.driver >= 13000 and portable_wheel:
        return Runtime("cu130")
    if gpu.driver >= 12060 and gpu.major < 10 and portable_wheel:
        return Runtime("cu126")
    # Custom distributions and future releases can provide a working system runtime.
    return Runtime("system")


def verify_torch(architecture, require_audio=False):
    import torch

    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("the Python interpreter needs CUDA PyTorch on one selected Jetson GPU")
    expected = tuple(map(int, architecture.split(".")))
    if torch.cuda.get_device_capability(0) != expected:
        raise RuntimeError(f"PyTorch is using a different CUDA device than the selected compute capability {architecture}")
    try:
        if (torch.ones(1, device="cuda", dtype=torch.float16) + 1).item() != 2:
            raise RuntimeError("the CUDA float16 kernel check failed")
        # Sophon uses BF16 matrix multiplication. Device discovery and a simple
        # kernel can still succeed with incompatible math libraries.
        block = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
        if (block @ block)[0, 0].item() != 16:
            raise RuntimeError("the CUDA bfloat16 matrix multiplication check failed")
    except RuntimeError as error:
        builds = ", ".join(torch.cuda.get_arch_list()) or "none reported"
        raise RuntimeError(f"PyTorch {torch.__version__} cannot execute on SM {architecture} "
                           f"(compiled targets: {builds}): {error}") from error
    if require_audio:
        import torchaudio

        resampled = torchaudio.functional.resample(torch.zeros(128), 24000, 16000)
        if resampled.numel() != 86:
            raise RuntimeError("the selected TorchAudio build failed the resampling check")
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=24000, n_fft=128, n_mels=16).to("cuda")
        spectrum = mel(torch.zeros(512, device="cuda"))
        if spectrum.shape[-2] != 16 or not torch.isfinite(spectrum).all().item():
            raise RuntimeError("the selected TorchAudio build failed the CUDA mel-spectrogram check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l4t", default="unknown")
    parser.add_argument("--verify-torch", metavar="MAJOR.MINOR")
    parser.add_argument("--require-audio", action="store_true")
    opts = parser.parse_args()
    try:
        if opts.verify_torch:
            verify_torch(opts.verify_torch, opts.require_audio)
            return
        index, gpu = cuda_gpu()
        libc_name, libc_version = platform.libc_ver()
        libc = tuple(map(int, libc_version.split(".")[:2])) if libc_name == "glibc" else (0, 0)
        choice = select_runtime(opts.l4t, gpu, sys.version_info[:2], libc)
        print(index, f"{gpu.major}.{gpu.minor}", gpu.driver, choice.source, choice.wheel)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Jetson runtime probe: {error}\n")


if __name__ == "__main__":
    main()
