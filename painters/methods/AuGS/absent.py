# stands in for open3d, OpenEXR and Imath, which the original imports and we do not install
import importlib


def __getattr__(name):
    if not name.startswith("__"):
        for package in ("open3d", "OpenEXR", "Imath"):
            try:
                return getattr(importlib.import_module(package), name)
            except (ImportError, AttributeError):
                pass
    raise AttributeError(f"{name}: install open3d, OpenEXR and Imath to use this")
