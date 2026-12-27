# Lets the originals in bases/ live in one process. Each imports its own modules by top-level name (`from scene import Scene`);
# while a module of bases/<Name>/ or painters_kernels.<Name> is compiled, those imports are rewritten to bases.<Name>.scene,
# or to what painters/upstream.json says. The files stay as they are. Imports by string (importlib) are not rewritten.
import ast
import functools
import json
import os
import sys
import types
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY = os.path.join(ROOT, "painters", "upstream.json")

with open(REGISTRY) as _f:
    UPSTREAM = json.load(_f)


@functools.lru_cache(maxsize=None)
def _import_map(base):
    names = {p.stem if p.is_file() else p.name for p in Path(ROOT, "bases", base).iterdir()
             if (p.suffix == ".py" if p.is_file() else any(p.rglob("*.py")))}
    return {**{n: f"bases.{base}.{n}" for n in names}, **UPSTREAM[base]["imports"]}


class _Rewrite(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def _target(self, dotted):
        top, _, rest = dotted.partition(".")
        if top not in self.names:
            return None
        return self.names[top] + ("." + rest if rest else "")

    def visit_ImportFrom(self, node):
        if node.level == 0:
            node.module = self._target(node.module) or node.module
        return node

    def visit_Import(self, node):
        for a in node.names:
            target = self._target(a.name)
            if target is None:
                continue
            if "." in a.name and a.asname is None:
                # would bind `bases` where the original binds its top-level name
                raise ImportError(f"painters/loader.py: `import {a.name}` is not supported")
            a.name, a.asname = target, a.asname or a.name
        return node


class _VendoredLoader(SourceFileLoader):
    def __init__(self, fullname, path, names):
        super().__init__(fullname, path)
        self.names = names

    def get_code(self, fullname):
        # no .pyc: a cached one would not notice a change of the rewrite
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)

    def source_to_code(self, data, path, *, _optimize=-1):
        tree = _Rewrite(self.names).visit(ast.parse(data, path))
        return compile(tree, path, "exec",
                       dont_inherit=True, optimize=_optimize)


class _VendoredFinder:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        parts = fullname.split(".")
        if len(parts) < 2 or parts[0] not in ("bases", "painters_kernels") or parts[1] not in UPSTREAM:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            names = _import_map(parts[1]) if parts[0] == "bases" else UPSTREAM[parts[1]]["imports"]
            spec.loader = _VendoredLoader(fullname, spec.loader.path, names)
            spec.cached = None
        return spec


def install():
    if _VendoredFinder not in sys.meta_path:
        sys.meta_path.insert(0, _VendoredFinder)


# A copy of an original's function that sees `names` in place of its module's own globals.
def with_globals(fn, **names):
    out = types.FunctionType(fn.__code__, {**fn.__globals__, **names}, fn.__name__,
                             fn.__defaults__, fn.__closure__)
    out.__kwdefaults__ = fn.__kwdefaults__
    return out
