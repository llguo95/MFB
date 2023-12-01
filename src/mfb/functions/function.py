"""Multi-fidelity function
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
from typing import List

# Third-party
from f3dasm import Function

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


@dataclass
class MultiFidelityFunction:
    """Thin wrapper class to package a multi-fidelity function
    for optimization purposes
    """

    fidelity_functions: List[Function] = None
    fidelity_parameters: List[float] = None
    costs: List[float] = None
