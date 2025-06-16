"""
Created by Axel Thevenot (2020)
https://github.com/AxelThevenot/Python_Benchmark_Test_Optimization_Function_Single_Objective

Contains ONLY the re-added functions that were removed in f3dasm
"""
#                                                                       Modules
# =============================================================================

# Third-party
import autograd.numpy as np
from f3dasm.datageneration.functions.adapters.pybenchfunction \
    import PyBenchFunction
from f3dasm.datageneration.functions import FUNCTIONS

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


class AlpineN1(PyBenchFunction):
    name = 'Alpine N. 1'
    continuous = True
    convex = False
    separable = True
    differentiable = False
    multimodal = True
    randomized_term = False
    parametric = False

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(self):
        d = self.dimensionality
        self.input_domain = np.array([[0, 10] for _ in range(d)])

    def get_param(self):
        return {}

    def get_global_minimum(self, d):
        X = np.array([0 for i in range(d)])
        return (
            self._retrieve_original_input(X),
            self(self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        res = np.sum(np.abs(X * np.sin(X) + 0.1 * X))
        return res


class AlpineN2(PyBenchFunction):
    name = 'Alpine N. 2'
    continuous = True
    convex = False
    separable = True
    differentiable = True
    multimodal = True
    randomized_term = False
    parametric = False

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(self):
        d = self.dimensionality
        self.input_domain = np.array([[0, 10] for _ in range(d)])

    def get_param(self):
        return {}

    def get_global_minimum(self, d):
        X = np.array([7.917 for i in range(d)])
        return (
            self._retrieve_original_input(X),
            self(self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        res = -np.prod(np.sqrt(X) * np.sin(X))
        return res


class Borehole(PyBenchFunction):
    name = "Borehole"
    continuous = True
    convex = False
    separable = False
    differentiable = True
    multimodal = True
    randomized_term = False
    parametric = False

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d == 8), "The dimension d must be 8"
        return (d == 8)

    def _set_parameters(self, fidelity=1,):
        self.input_domain = np.array([
            [.05, .15],  # r_w
            [100., 50000.],  # r
            [63070, 115600.],  # T_u
            [990., 1110.],  # H_u
            [63.1, 116.],  # T_l
            [700., 820.],  # H_l
            [1120., 1680.],  # L
            [9855., 12045.],  # K_w, also [1500., 15000.] is used
            # [1500., 15000.],  # K_w, also [9855., 12045.] is used
        ])
        self.fidelity = fidelity

    def get_param(self):
        return {}

    def get_global_minimum(self, d):
        X_scaled = np.array([1., 0., 1., 1., 1., 0., 0., 1.])
        X = X_scaled * \
            (self.input_domain[:, 1] - self.input_domain[:, 0]
             ) + self.input_domain[:, 0]
        return (
            self._retrieve_original_input(X),
            self(self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        r_w, r, T_u, H_u, T_l, H_l, L, K_w = X
        if self.fidelity == 0:
            res = 5 * T_u * (H_u - H_l) / (np.log(r / r_w) * (
                1.5 + 2 * L * T_u / (np.log(r / r_w) * r_w ** 2 * K_w) + T_u / T_l))
        else:
            res = 2 * np.pi * T_u * (H_u - H_l) / (np.log(r / r_w) * (
                1 + 2 * L * T_u / (np.log(r / r_w) * r_w ** 2 * K_w) + T_u / T_l))
        return res


class Borehole_extended(PyBenchFunction):
    name = "Borehole_extended"
    continuous = True
    convex = False
    separable = False
    differentiable = True
    multimodal = True
    randomized_term = False
    parametric = False

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d == 8), "The dimension d must be 8"
        return (d == 8)

    def _set_parameters(self, fidelity=1):
        self.input_domain = np.array([
            [.05, .15],  # r_w
            [100., 50000.],  # r
            [63070, 115600.],  # T_u
            [990., 1110.],  # H_u
            [63.1, 116.],  # T_l
            [700., 820.],  # H_l
            [1120., 1680.],  # L
            # [9855., 12045.],  # K_w, also [1500., 15000.] is used
            [1500., 15000.],  # K_w, also [9855., 12045.] is used
        ])
        self.fidelity = fidelity

    def get_param(self):
        return {}

    def get_global_minimum(self, d):
        X_scaled = np.array([1., 0., 1., 1., 1., 0., 0., 1.])
        X = X_scaled * \
            (self.input_domain[:, 1] - self.input_domain[:, 0]
             ) + self.input_domain[:, 0]
        return (
            self._retrieve_original_input(X),
            self(self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        r_w, r, T_u, H_u, T_l, H_l, L, K_w = X
        if self.fidelity == 0:
            res = 5 * T_u * (H_u - H_l) / (np.log(r / r_w) * (
                1.5 + 2 * L * T_u / (np.log(r / r_w) * r_w ** 2 * K_w) + T_u / T_l))
        else:
            res = 2 * np.pi * T_u * (H_u - H_l) / (np.log(r / r_w) * (
                1 + 2 * L * T_u / (np.log(r / r_w) * r_w ** 2 * K_w) + T_u / T_l))
        return res


class Exponential(PyBenchFunction):
    name = "Exponential"
    continuous = True
    convex = True
    separable = True
    differentiable = True
    multimodal = False
    randomized_term = False
    parametric = False

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(self):
        d = self.dimensionality
        self.input_domain = np.array([[-1, 1] for _ in range(d)])

    def get_param(self):
        return {}

    def get_global_minimum(self, d):
        X = np.array([0 for _ in range(d)])
        return (
            self._retrieve_original_input(X),
            self(self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        res = -np.exp(-0.5 * np.sum(X**2))
        return res


class PermZeroDBeta(PyBenchFunction):
    name = "Perm 0, d, beta"
    continuous = True
    convex = True
    separable = False
    differentiable = True
    multimodal = False
    randomized_term = False
    parametric = True

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(self, beta=10):
        d = self.dimensionality
        self.input_domain = np.array([[-d, d] for _ in range(d)])
        self.beta = beta

    def get_param(self):
        return {"beta": self.beta}

    def get_global_minimum(self, d):
        X = np.array([1 / (i + 1) for i in range(d)])
        return (self._retrieve_original_input(X), self(
            self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        d = X.shape[0]
        res = np.sum(
            [
                (np.sum([((j + 1) + self.beta * (X[j] ** (i + 1) - j ** (i + 1)))
                 for j in range(d)])) ** 2
                for i in range(d)
            ]
        )
        return res


class PermDBeta(PyBenchFunction):
    name = "Perm d, beta"
    continuous = True
    convex = False
    separable = False
    differentiable = True
    multimodal = True
    randomized_term = False
    parametric = True

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(self, beta=0.5):
        d = self.dimensionality
        self.input_domain = np.array([[-d, d] for _ in range(d)])
        self.beta = beta

    def get_param(self):
        return {"beta": self.beta}

    def get_global_minimum(self, d):
        X = np.array([1 / (i + 1) for i in range(d)])
        return (self._retrieve_original_input(X), self(
            self._retrieve_original_input(X)
        ))

    def evaluate(self, X):
        d = X.shape[0]
        j = np.arange(1, d + 1)
        res = np.sum([np.sum((j**i + self.beta) * (
            (X / j) ** i - 1)) ** 2 for i in range(1, d + 1)])
        return res


class Schwefel2_22(PyBenchFunction):
    name = "Schwefel 2.22"
    continuous = True
    convex = True
    separable = True
    differentiable = False
    multimodal = False
    randomized_term = False
    parametric = False

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(
        self,
    ):
        d = self.dimensionality
        self.input_domain = np.array([[-100, 100] for _ in range(d)])

    def get_param(self):
        return {}

    def get_global_minimum(self, d):
        X = np.array([0 for _ in range(d)])
        return (
            self._retrieve_original_input(X),
            self(self._retrieve_original_input(X))
        )

    def evaluate(self, X):
        res = np.sum(np.abs(X)) + np.prod(np.abs(X))
        return res


class SobolGstar(PyBenchFunction):
    name = "Sobol G star"
    continuous = True
    convex = False
    separable = False
    differentiable = True
    multimodal = True
    randomized_term = False
    parametric = True

    @classmethod
    def is_dim_compatible(cls, d):
        assert (d is None) or (
            isinstance(d, int) and (not d < 0)
        ), "The dimension d must be None or a positive integer"
        return (d is None) or (d > 0)

    def _set_parameters(self):
        d = self.dimensionality
        self.input_domain = np.array([[0, 1] for _ in range(d)])

        np.random.seed(self.seed)
        self.alpha = np.random.gamma(
            shape=3/2, scale=2/3, size=self.dimensionality)
        self.delta = np.random.rand(self.dimensionality)

        self.a = np.random.gamma(shape=2, scale=2, size=self.dimensionality)
        # self.a = self.alpha / np.sqrt(Si_target * (1 + 2 * self.alpha)) - 1

        Vi = self.alpha ** 2 / ((1 + 2 * self.alpha) * (1 + self.a) ** 2)
        V = np.prod(1 + Vi) - 1

        self.S1 = Vi / V
        self.ST = Vi / V * np.prod(1 + Vi) / (1 + Vi)

    def set_Vi_target(self, Vi_target):
        self.a = self.alpha / np.sqrt(Vi_target * (1 + 2 * self.alpha)) - 1

        Vi = self.alpha ** 2 / ((1 + 2 * self.alpha) * (1 + self.a) ** 2)
        V = np.prod(1 + Vi) - 1

        self.S1 = Vi / V
        self.ST = Vi / V * np.prod(1 + Vi) / (1 + Vi)

    def get_param(self):
        return {"a": self.a, "alpha": self.alpha, "delta": self.delta}

    def get_global_minimum(self, d=None):
        X = .5 - self.delta + (.5 - self.delta < 0)  # min. of the original
        # X = 1 - self.delta  # max. of the original
        return (self._retrieve_original_input(X), self(
            self._retrieve_original_input(X)
        ))

    def evaluate(self, X):
        res = np.prod(
            ((1 + self.alpha) * np.abs(2 * ((X + self.delta) % 1) - 1)
             ** self.alpha + self.a) / (1 + self.a)  # + (((X + self.delta) % 1) - .5)
        )
        return res  # remove minus sign for original formulation


# Extend f3dasm FUNCTIONS list to include function classes defined above
FUNCTIONS.extend(
    [
        AlpineN1,
        AlpineN2,
        Borehole,
        Borehole_extended,
        Exponential,
        PermZeroDBeta,
        PermDBeta,
        Schwefel2_22,
        SobolGstar,
    ]
)
