"""Extensions of the f3dasm _Augmentor and Function classes.

Implementations include:

- Classes to warp, scale and add noise to data
- Wrapper classes extending f3dasm functions

Refer to the f3dasm documentation to learn more about data augmentors
and functions.
"""

#                                                                       Modules
# =============================================================================

# Third-party
import numpy as np
from sklearn.preprocessing import StandardScaler
from f3dasm.datageneration.functions import Function
from f3dasm.datageneration.functions.adapters.augmentor import _Augmentor

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


def warp(input_row: np.ndarray) -> np.ndarray:
    """Example bijective function from [0, 1] to itself
    """
    input_row = input_row ** 2
    return input_row


def reverse_warp(input_row: np.ndarray) -> np.ndarray:
    """Mathematical inverse of warp()
    """
    input_row = input_row ** .5
    return input_row


def scale_factor(input_row: np.ndarray) -> np.ndarray:
    """Scale factor function
    """
    input_row_scaled = 4. * input_row - 1.
    return input_row_scaled


class Warp(_Augmentor):
    """Input warping data augmentor class
    """

    def __init__(self, warp, aug_coeff, reverse_warp=None,) -> None:
        super().__init__()
        self.warp = warp
        self.reverse_warp = reverse_warp
        self.aug_coeff = aug_coeff

    def augment(self, input_row: np.ndarray) -> np.ndarray:
        """Constructs convex combination of exact input and distorted input
        """
        res = self.aug_coeff * input_row + \
            (1 - self.aug_coeff) * self.warp(input_row)
        return res


class Scale(_Augmentor):
    """Output scaling data augmentor class
    """

    def __init__(self, scale_factor, aug_coeff) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        self.aug_coeff = aug_coeff

    def _scale(
            self, input_row: np.ndarray, output_row: np.ndarray
    ) -> np.ndarray:
        output_row_scaled = np.mean(
            output_row * self.scale_factor(
                input_row=np.array(input_row)
            ), axis=1, keepdims=True
        )
        return output_row_scaled

    def augment(
            self, input_row: np.ndarray, output_row: np.ndarray
    ) -> np.ndarray:
        """Constructs convex combination of exact output and distorted output
        """
        res = self.aug_coeff * output_row \
            + (1 - self.aug_coeff) * self._scale(input_row, output_row)
        return res

    def reverse_augment(self, output: np.ndarray) -> np.ndarray:
        return super().reverse_augment(output)


class NoiseInterpolator(_Augmentor):
    """Additive white noise data augmentor class
    """

    def __init__(self, noise_var, aug_coeff=None) -> None:
        super().__init__()
        self.noise_var = noise_var
        self.aug_coeff = aug_coeff

    def augment(self, input_row: np.ndarray) -> np.ndarray:
        """Constructs convex combination of exact output and distorted output
        """
        # Initialize and fit scaler
        scaler = StandardScaler()
        # Fit and scale the input
        input_row_scaled = scaler.fit_transform(input_row)
        # Construct white noise of the same shape as the input
        noise = self.noise_var * np.random.randn(*input_row_scaled.shape)

        # Combine the scaled input and the noise
        if self.aug_coeff is None:
            input_row_scaled_augmented = input_row_scaled + noise
        else:
            input_row_scaled_augmented = input_row_scaled + \
                (1 - self.aug_coeff) * noise

        # Scale the input back
        input_row_augmented = scaler.inverse_transform(
            input_row_scaled_augmented
        )
        return input_row_augmented

    def reverse_augment(self, output: np.ndarray) -> np.ndarray:
        return super().reverse_augment(output)


class FixedCoordinateBaseFun(Function):

    def __init__(self, seed=None, base_fun=None, base_dimensionality=None, fixed_dimension_array: np.ndarray = None,
                 fixed_coordinate_array: np.ndarray = None, scale_bounds: np.ndarray = None,
                 ):
        super().__init__(seed)
        self.base_fun: Function = base_fun
        self.base_dimensionality = base_dimensionality
        self.fixed_dimension_array = fixed_dimension_array
        self.fixed_coordinate_array = fixed_coordinate_array
        self.scale_bounds = scale_bounds

    def get_name(self):
        return self.base_fun.get_name()

    def __call__(self, input_x: np.ndarray):

        free_dimension_array = np.array([i for i in range(
            self.base_dimensionality) if i not in self.fixed_dimension_array])

        input_x_augmented = np.zeros(
            shape=(len(input_x), self.base_dimensionality))

        input_x_augmented[:, free_dimension_array] = input_x
        input_x_augmented[:,
                          self.fixed_dimension_array] += self.fixed_coordinate_array

        res = self.base_fun(input_x=input_x_augmented)
        return res


class NoisyBaseFun(Function):
    """Noisy low-fidelity function class
    """

    def __init__(
            self, seed=None, base_fun=None,
            dimensionality=None, noise_augmentor=None,
    ):
        super().__init__(seed)
        self.base_fun: Function = base_fun
        self.dimensionality = dimensionality
        self.noise_augmentor: NoiseInterpolator = noise_augmentor
        self.scale_bounds = base_fun.scale_bounds
        self.name = base_fun.name

    def get_name(self):
        return self.base_fun.get_name()

    def __call__(self, input_x: np.ndarray):
        res = self.noise_augmentor.augment(input_row=self.base_fun(input_x))
        return res


class BiasedBaseFun(Function):
    """Biased low-fidelity function class
    """

    def __init__(
            self, seed=None, base_fun=None, dimensionality=None,
            scale_augmentor=None, warp_augmentor=None,
    ):
        super().__init__(seed)
        self.base_fun: Function = base_fun
        self.dimensionality = dimensionality
        self.scale_augmentor: Scale = scale_augmentor
        self.warp_augmentor: Warp = warp_augmentor
        self.scale_bounds = base_fun.scale_bounds
        self.name = base_fun.name

    def __call__(self, input_x: np.ndarray):
        if type(input_x).__name__ == 'ExperimentData':
            # Return the values of input_x if it is ExperimentData
            input_x = input_x.get_input_data().values
        res = 0.
        if self.warp_augmentor is not None:
            # Apply warping if a warp augmentor is specified
            input_x = self.warp_augmentor.augment(input_row=input_x)
        if self.scale_augmentor is not None:
            # Apply scaling if a scale augmentor is specified
            res = self.scale_augmentor.augment(
                input_row=input_x, output_row=self.base_fun(input_x)
            )
        return res
