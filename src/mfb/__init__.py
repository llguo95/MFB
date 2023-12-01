"""
mfb - multi-fidelity benchmarking

Author: Leo Guo (L.L.Guo@tudelft.nl)
"""

#                                                                       Modules
# =============================================================================

# Local
from . import (machinelearning, optimization, functions, sampling, utils)
from .run_optimization import run_multi_fidelity_optimization, run_optimization_with_doe

#                                                        Authorship and Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'
