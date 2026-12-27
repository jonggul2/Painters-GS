# scipy renamed the `eigvals` argument of eigh
import types

from scipy import linalg

from bases.AuGS.submodules.wpca.wpca import WPCA as _WPCA
from painters.loader import with_globals


def _eigh(a, eigvals):
    return linalg.eigh(a, subset_by_index=eigvals)


class WPCA(_WPCA):
    _fit_precentered = with_globals(_WPCA._fit_precentered, linalg=types.SimpleNamespace(eigh=_eigh))
