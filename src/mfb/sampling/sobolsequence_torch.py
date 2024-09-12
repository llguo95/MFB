#                                                                       Modules
# =============================================================================


# Third-party
import numpy as np
import f3dasm
from SALib.util import compute_groups_matrix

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


class SaltelliSequence_torch(f3dasm.Sampler):
    """Sampling via Saltelli Sequencing with PyTorch"""

    def __init__(self, design: f3dasm.Domain, seed: int = None, number_of_samples: int = None, scramble=True,):
        super().__init__(design, seed, number_of_samples)
        self.scramble = scramble

    def get_samples(self, numsamples: int = None, numgroups: int = None,) -> f3dasm.ExperimentData:
        continuous = self.design.get_continuous_input_parameters()
        D = len(continuous)
        if numsamples is not None:
            N = max(D + 2, numsamples - numsamples % (D + 2))
        if numgroups is not None:
            N = numgroups * (D + 2)
        if numsamples is None and numgroups is None:
            N = self.number_of_samples
        return super().get_samples(numsamples=N)

    def sample_continuous(self, numsamples: int, groups=False):
        r"""Function to build N * (D + 2) quantity of D-dimensional Saltelli-Sobol' 
            variance-based analysis samples given N quantity of 2 * D-dimensional 
            quasi-randomly distributed samples.
        Args:
            groups: (optional) list of str indicating which group each design 
                variable belongs to
        Returns:
            saltelli_sequence: (N * (D + 2), D)-shaped numpy array as constructed
                in [1]

        [1] Saltelli, Andrea, et al. "Variance based sensitivity analysis of model 
            output. Design and estimator for the total sensitivity index." 
            Computer physics communications 181.2 (2010): 259-270.
        """

        continuous = self.design.get_continuous_input_parameters()

        D = len(continuous)
        N = max(1, numsamples // (D + 2))

        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=np.tile([0.0, 1.0], (2 * D, 1)),
            dimensionality=2 * D,
        )

        sampler = SobolSequence_torch(
            design=data_parameter_domain, seed=self.seed, scramble=self.scramble
        )
        base_sequence = sampler.sample_continuous(numsamples=N)

        if not groups:
            Dg = D
        else:
            G, group_names = compute_groups_matrix(groups)
            Dg = len(set(group_names))

        saltelli_sequence = np.zeros([(Dg + 2) * N, D])

        index = 0

        for i in range(N):
            # Copy matrix "A"
            for j in range(D):
                saltelli_sequence[index, j] = base_sequence[i, j]

            index += 1

            # Cross-sample elements of "B" into "A"
            for k in range(Dg):
                for j in range(D):
                    if (not groups and j == k)\
                            or (groups and group_names[k] == groups[j]):
                        saltelli_sequence[index, j] = base_sequence[i, j + D]
                    else:
                        saltelli_sequence[index, j] = base_sequence[i, j]

                index += 1

            # Copy matrix "B"
            for j in range(D):
                saltelli_sequence[index, j] = base_sequence[i, j + D]

            index += 1

        # stretch samples
        saltelli_sequence = self._stretch_samples(saltelli_sequence)

        return saltelli_sequence
