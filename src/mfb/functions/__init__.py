#                                                                       Modules
# =============================================================================

# Local
from .function import MultiFidelityFunction
from .fidelity_augmentors import \
    NoiseInterpolator, NoisyBaseFun, Scale, Warp, BiasedBaseFun, FixedCoordinateBaseFun
from . import pybenchfunction
from .pybenchfunction import FUNCTIONS
# from .wirebond_function import *

import f3dasm

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'


def find_function(query: str) -> f3dasm.Function:
    """Find a function from the f3dasm.functions submodule
    Parameters
    ----------
    query
        string representation of the requested function
    Returns
    -------
        class of the requested function
    """
    try:
        return list(filter(
            lambda function: function.__name__ == query, FUNCTIONS
        ))[0]
    except IndexError:
        return ValueError(f'Function {query} not found!')
