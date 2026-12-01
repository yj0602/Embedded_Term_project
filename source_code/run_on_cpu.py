"""Run a Week 12 module on one Windows logical CPU."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import runpy
import sys


def pin_to_cpu(requested_core: int | None) -> int:
    """Pin the current process to one CPU from its allowed Windows mask."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = ()
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    mask_pointer = ctypes.POINTER(ctypes.c_size_t)
    kernel32.GetProcessAffinityMask.argtypes = (
        wintypes.HANDLE, mask_pointer, mask_pointer
    )
    kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
    kernel32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL

    process = kernel32.GetCurrentProcess()
    allowed_mask = ctypes.c_size_t()
    system_mask = ctypes.c_size_t()
    if not kernel32.GetProcessAffinityMask(
        process, ctypes.byref(allowed_mask), ctypes.byref(system_mask)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    if not allowed_mask.value:
        raise ValueError("Windows did not report an allowed CPU mask")

    allowed_cores = [
        core for core in range(allowed_mask.value.bit_length())
        if allowed_mask.value & (1 << core)
    ]
    core = allowed_cores[-1] if requested_core is None else requested_core
    if core not in allowed_cores:
        allowed = ", ".join(map(str, allowed_cores))
        raise ValueError(f"CPU {core} is unavailable. Allowed CPU numbers: {allowed}")
    if not kernel32.SetProcessAffinityMask(process, 1 << core):
        raise ctypes.WinError(ctypes.get_last_error())
    return core


def main() -> None:
    modules = {
        "train": "week12_sac.train",
        "evaluate": "week12_sac.evaluate",
        "visualize": "week12_sac.visualize",
        "inspect": "week12_sac.inspect_environment",
    }
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cpu-core", type=int, help="default: highest allowed CPU")
    parser.add_argument("--mode", choices=modules, default="train",
                        help="default: train. Other arguments go to the selected module.")
    args, module_args = parser.parse_known_args()
    if sys.platform != "win32":
        parser.error("Use Windows Python in PowerShell to pin a Windows logical CPU.")
    try:
        core = pin_to_cpu(args.cpu_core)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    module = modules[args.mode]
    print(f"Windows logical CPU: {core} | module: {module}", flush=True)
    sys.argv = [module, *module_args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
