#                                                                       Modules
# =============================================================================

# Locals
from .sobolsequence_torch import SobolSequence_torch, SaltelliSequence_torch
from .grid import Grid
from .ssadoe import qrdoe_to_ssadoe, generate_qr_ssadoe, plot_S1_convergence

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'
