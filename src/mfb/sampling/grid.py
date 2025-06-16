#                                                                       Modules
# =============================================================================


# Third-party
import numpy as np
import f3dasm


#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'Martin van der Schelling']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


class Grid(f3dasm.Sampler):

    def __init__(self, design: f3dasm.Domain, seed: int = None, number_of_samples: int = None,):
        super().__init__(design, seed, number_of_samples)

    def get_samples(self, numsamples: int = None, numgroups: int = None,) -> f3dasm.ExperimentData:
        continuous = self.design.get_continuous_input_parameters()
        dimensions = len(continuous)
        numsamples_per_axis = int(np.floor(numsamples ** (1 / dimensions)))
        N = numsamples_per_axis ** dimensions
        return super().get_samples(numsamples=N)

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

        numsamples_per_axis = int(np.floor(numsamples ** (1 / dimensions)))
        samples_axis_list = [np.linspace(
            0., 1., numsamples_per_axis)] * dimensions
        samples = np.stack(
            np.meshgrid(*samples_axis_list)
        ).T.reshape(-1, dimensions)

        # stretch samples
        samples = self._stretch_samples(samples)
        return samples
