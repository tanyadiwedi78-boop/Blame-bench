# Blame-bench Phase 5 on Colab, cell 1 of 2: the packages, and the versions this session actually has.
# Run this cell before the run cell. It installs only what is missing, and it prints what it found, so a
# dependency problem shows up here in ten seconds instead of an hour into training.

import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version as package_version

PACKAGES = ["torch", "transformers", "bitsandbytes", "peft", "datasets", "accelerate", "huggingface_hub"]
# LFM2.5 needs transformers 5 or newer. Nothing else is pinned: the run cell only needs these present, and
# pinning the versions a Kaggle image happened to carry would break on the next Colab image for no reason.
MIN_TRANSFORMERS_MAJOR = 5


def installed(name: str) -> str:
    """The installed version of one package, or an empty string when it is not installed."""
    try:
        return package_version(name)
    except PackageNotFoundError:
        return ""


def install(name: str) -> None:
    """Installs or upgrades one package, and stops the cell when pip cannot."""
    print("installing " + name, flush=True)
    code = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", name])
    if code != 0:
        raise SystemExit("pip could not install " + name + "; check that this Colab session has internet, "
                         "then run this cell again")


def transformers_is_new_enough() -> bool:
    """Whether the installed transformers is 5 or newer, which is the floor for the lfm2 architecture."""
    text = installed("transformers")
    if not text:
        return False
    major = int(text.split(".")[0])
    return major >= MIN_TRANSFORMERS_MAJOR


def print_versions() -> None:
    """Every package this run needs, with the version that is installed right now."""
    print("installed versions:", flush=True)
    for name in PACKAGES:
        print("  " + name + " " + (installed(name) or "not installed"), flush=True)


def print_gpu() -> None:
    """Which GPU this session got, because the run cell stops without one."""
    import torch
    print("cuda available: " + str(torch.cuda.is_available()), flush=True)
    if torch.cuda.is_available():
        print("gpu: " + torch.cuda.get_device_name(0), flush=True)
        return
    print("no GPU: open Runtime, Change runtime type, choose T4 GPU under Hardware accelerator, save, "
          "then run both cells again", flush=True)


def main() -> None:
    """Installs what is missing, then prints what this session will actually use."""
    for name in PACKAGES:
        if not installed(name):
            install(name)
    if not transformers_is_new_enough():
        install("transformers>=" + str(MIN_TRANSFORMERS_MAJOR) + ".0.0")
    print_versions()
    print_gpu()


if __name__ == "__main__":
    main()
