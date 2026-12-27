import ast
import importlib
import os
from argparse import ArgumentParser, Namespace


def load_cfg_args(model_path):
    p = os.path.join(model_path, "cfg_args")
    if not os.path.isfile(p):
        raise SystemExit(f"cfg_args not found under '{model_path}' -- is -m pointing at a trained model directory?")
    with open(p) as f:
        call = ast.parse(f.read().strip(), p, "eval").body
    if not isinstance(call, ast.Call) or getattr(call.func, "id", None) != "Namespace" or call.args:
        raise ValueError(f"{p} is not a Namespace(...) record")
    return Namespace(**{k.arg: ast.literal_eval(k.value) for k in call.keywords})


def _group_fields(args, groups):
    names = set()
    for g in groups:
        if g is not None:
            names |= set(vars(g.extract(args)))
    return names


def _base_declared(base, already):
    out = {}
    arguments = importlib.import_module(f"bases.{base}.arguments")
    for k, v in vars(arguments.ModelParams(ArgumentParser())).items():
        k = k[1:] if k.startswith("_") else k
        if k not in already:
            out[k] = v
    return out


# the parameter groups with their defaults, the other options only where they differ from the default
def cfg_args_dict(base, args, parser, groups, overrides=None):
    always = _group_fields(args, groups)
    out = {}
    for k, v in vars(args).items():
        is_default = (v == parser.get_default(k))
        if k in always or not is_default:
            out[k] = v
    out.update(_base_declared(base, out))
    out.update(overrides or {})
    return out
