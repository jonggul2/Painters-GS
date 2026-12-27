import argparse
import importlib
import os

from painters import loader

_METHODS = os.path.join(loader.ROOT, "painters", "methods")


def add_model_path(parser, **kw):
    parser.add_argument("--model_paths", "--model_path", "-m", required=True, **kw)


def base_names():
    return sorted(n for n in os.listdir(_METHODS) if os.path.isfile(os.path.join(_METHODS, n, "train.py")))


def import_entry(base, entry):
    return importlib.import_module(f"painters.methods.{base}.{entry}")


# before torch and the originals are imported: some of them put a tensor on the GPU at import
def select_gpu(argv):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--gpu", default="-1")
    gpu = pre.parse_known_args(argv)[0].gpu
    if gpu != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
