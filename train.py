import argparse
import ctypes
import os
import sys

from painters.registry import base_names, import_entry, select_gpu


BASES = base_names()
MODES = ["vanilla", "painters"]


def main():
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--base", default="ResGS", choices=BASES)
    pre.add_argument("--mode", default="painters", choices=MODES)
    known, rest = pre.parse_known_args()
    select_gpu(rest)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    ctypes.CDLL(None).mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD: freed images go back to the system

    sys.argv = [sys.argv[0], "--base", known.base, "--mode", known.mode] + rest
    import_entry(known.base, "train").main()


if __name__ == "__main__":
    main()
