# stands in for imageio, plas, viser, nerfview and turtle, which the original imports and we do not install
import importlib


def _later(module, name):
    def call(*args, **kw):
        return getattr(importlib.import_module(module), name)(*args, **kw)
    return call


# BetaModel.save_png and load_png work where the packages are installed
imwrite = _later("imageio", "imwrite")
imread = _later("imageio", "imread")
sort_with_plas = _later("plas", "sort_with_plas")


# scene/beta_viewer.py needs these names to be imported
class ViserServer:
    pass


class Viewer:
    pass


class RenderTabState:
    pass


# gsplat's rendering.py has a stray `from turtle import color`, which would load tkinter
color = None
