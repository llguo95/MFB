#                                                                       Modules
# =============================================================================


# Third-party
import numpy as np
import f3dasm

# Third-party extension
from torch.quasirandom import SobolEngine


#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'Martin van der Schelling']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


class SobolSequence_torch(f3dasm.Sampler):
    """Sampling via Sobol Sequencing with PyTorch"""

    def __init__(self, design: f3dasm.Domain, seed: int = None, number_of_samples: int = None, scramble=True,):
        super().__init__(design, seed, number_of_samples)
        self.scramble = scramble

    def sample_continuous(self, numsamples: int) -> np.ndarray:
        """Sample from continuous space

        Parameters
        ----------
        numsamples
            number of samples

        Returns
        -------
            samples
        """
        continuous = self.design.get_continuous_input_parameters()
        dimensions = len(continuous)

        sobolengine = SobolEngine(
            dimension=dimensions, scramble=self.scramble, seed=self.seed)
        samples = sobolengine.draw(numsamples).numpy()

        # stretch samples
        samples = self._stretch_samples(samples)
        return samples
