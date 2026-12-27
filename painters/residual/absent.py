# stands in for jaxtyping, einops and laspy, which the original imports and we do not install
class Shaped:
    def __class_getitem__(cls, item):
        return item[0]


def repeat(*args, **kw):
    raise RuntimeError("einops.repeat is not available: use painters.residual.model")
