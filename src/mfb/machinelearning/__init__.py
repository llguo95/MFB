#                                                                       Modules
# =============================================================================

# Standard

from .gpr import (
    Sogpr,
    Sogpr_Parameters,
    Cokgj,
    Cokgj_Parameters,
    MultitaskGPR,
    MultitaskGPR_Parameters,
)
from .acquisition_functions import (
    UpperConfidenceBound,
    ExpectedImprovement,
    VFUpperConfidenceBound,
)

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================
