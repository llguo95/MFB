"""Gaussian process regression methods.

In case you would like to implement your own Gaussian process regression model,
it generally requires the following elements:

- A data class containing the hyperparameters of the regression model
- A regressor class containing the core computations to get from training data
to a posterior distribution when the hyperparameters are provided
- A wrapper class to combine instantiated hyperparameter and regressor objects
(optional)
- A `train` function giving rise to a surrogate model
    - Can e.g. be inherited from `TorchGPRegressor`
- A `predict` function giving rise to a posterior distribution at the queried
input points
    - Can e.g. be inherited from `TorchGPSurrogate`
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass, field
import warnings
from typing import Any, List
import functools
import math

# Local
from .adapters.torch_implementations import TorchGPRegressor
from .regression import Surrogate

# Third-party
import f3dasm
import torch
import gpytorch
from gpytorch.constraints import Interval
from gpytorch.priors import Prior
from gpytorch.models import ExactGP
from gpytorch.models.exact_prediction_strategies import \
    DefaultPredictionStrategy as GPyTorch_PredictionStrategy
import linear_operator

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'gpytorch authors']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


@dataclass
class Sogpr_Parameters:
    """(Pre-initialized) hyperparameters for single-fidelity \
        Gaussian process regression in pytorch
    """

    likelihood: gpytorch.likelihoods.Likelihood \
        = gpytorch.likelihoods.GaussianLikelihood()
    mean: gpytorch.means.Mean = gpytorch.means.ZeroMean()
    kernel: gpytorch.kernels.Kernel = gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel())
    noise_fix: bool = False
    opt_algo: torch.optim.Optimizer = torch.optim.Adam
    opt_algo_kwargs: dict = field(default_factory=dict)
    verbose_training: bool = False
    training_iter: int = 50
    prediction_strategy: Any = None


class ExactGPModel(ExactGP):
    """Exact Gaussian process regression model
    """

    num_outputs = 1

    def __init__(
            self, train_x, train_y, likelihood, mean_module, covar_module
    ):
        """_summary_

        Args:
            train_x (torch.tensor): Input training data
            train_y (torch.tensor): Output training data
            likelihood (gpytorch.likelihood.Likelihood): Likelihood function
            mean_module (gpytorch.means.Mean): Prior mean function
            covar_module (gpytorch.kernels.Kernel): Prior covariance function
        """
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = mean_module
        self.covar_module = covar_module

        # self.base_covar_module = covar_module
        # self.covar_module = gpytorch.kernels.InducingPointKernel(
        #     base_kernel=self.base_covar_module, inducing_points=train_x[:500, :].clone(), likelihood=likelihood)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class Sogpr(TorchGPRegressor):

    def __init__(
        self,
        regressor=ExactGPModel,
        parameter: Sogpr_Parameters = Sogpr_Parameters(),
        train_data: f3dasm.design.experimentdata.ExperimentData = None,
        design: f3dasm.design.Domain = None,
    ):
        """Wrapper to combine regression model with parameter.

        Args:
            regressor (ExactGPModel): The regression model.
            parameter (Sogpr_Parameters): The parameter.
            train_data (f3dasm.design.experimentdata.ExperimentData):
                GP training data. Defaults to None.
            design (f3dasm.design.Domain): The design domain which provides
                the training data.
        """

        super().__init__(
            regressor=regressor,
            parameter=parameter,
            train_data=train_data,
            design=design,
        )


class MultifidelityGPModel(ExactGP):

    def __init__(self, train_x, train_y, likelihood):
        """Multifidelity Gaussian process PyTorch model base class
        Args:
            train_x (List[torch.tensor]): Input training data per fidelity
            train_y (List[torch.tensor]): Output training data per fidelity
            likelihood (gpytorch.likelihoods.Likelihood): Likelihood function
        """
        # _imports.check()
        super(MultifidelityGPModel, self).__init__(
            train_x, train_y, likelihood)

    def __call__(self, *args, **kwargs):
        """Method to evaluate the model at the the specified arguments.
        Adapted from gpytorch.
        """
        train_inputs = list(
            self.train_inputs) if self.train_inputs is not None else []
        inputs = args[0]

        # Training mode: optimizing
        if self.training:
            if self.train_inputs is None:
                raise RuntimeError(
                    "train_inputs, train_targets \
                        cannot be None in training mode. "
                    "Call .eval() for prior predictions, or call \
                        .set_train_data() to add training data."
                )
            if gpytorch.settings.debug.on():
                if not all(torch.equal(train_input, input)
                           for train_input, input in zip(train_inputs, inputs)
                           ):
                    raise RuntimeError(
                        "You must train on the training inputs!")
            res = super().__call__(*inputs, **kwargs)
            return res

        # Prior mode
        elif gpytorch.settings.prior_mode.on() or \
                self.train_inputs is None or self.train_targets is None:
            full_inputs = args
            full_output = super(gpytorch.models.ExactGP, self).__call__(
                *full_inputs, **kwargs)
            if gpytorch.settings.debug().on():
                if not isinstance(
                        full_output,
                        gpytorch.distributions.MultivariateNormal):
                    raise RuntimeError(
                        "ExactGP.forward must return a MultivariateNormal")
            return full_output

        # Posterior mode
        else:
            if gpytorch.settings.debug.on():
                if all(torch.equal(train_input, input)
                       for train_input, input in zip(train_inputs, inputs)):
                    warnings.warn(
                        "The input matches the stored training data. \
                            Did you forget to call model.train()?",
                        gpytorch.GPInputWarning,
                    )

            # Compute full output
            full_output = super(gpytorch.models.ExactGP, self).__call__(
                train_inputs, inputs, **kwargs)

            if gpytorch.settings.debug().on():
                if not isinstance(
                    full_output, gpytorch.distributions.MultivariateNormal
                ):
                    raise RuntimeError(
                        "ExactGP.forward must return a MultivariateNormal")
            full_mean, full_covar = \
                full_output.loc, full_output.lazy_covariance_matrix

            # Determine the shape of the joint distribution
            batch_shape = full_output.batch_shape
            joint_shape = full_output.event_shape
            tasks_shape = joint_shape[1:]  # For multitask learning
            test_shape = torch.Size(
                [joint_shape[0] - self.prediction_strategy.train_shape[0],
                 *tasks_shape])

            # Make the prediction
            with gpytorch.settings.cg_tolerance(
                gpytorch.settings.eval_cg_tolerance.value()
            ):
                predictive_mean, predictive_covar = \
                    self.prediction_strategy.exact_prediction(
                        full_mean.float(), full_covar.float()
                    )

            # Reshape predictive mean to match the appropriate event shape
            predictive_mean = predictive_mean.view(
                *batch_shape, *test_shape).contiguous()
            return full_output.__class__(predictive_mean, predictive_covar)


class MultiFidelityPredictionStrategy(GPyTorch_PredictionStrategy):
    """Prediction strategy to cache covariance and mean values.
    Adapted from gpytorch.
    """

    def __init__(
            self, train_inputs, train_prior_dist, train_labels, likelihood,
            root=None, inv_root=None
    ):
        super().__init__(torch.cat(train_inputs), train_prior_dist,
                         torch.cat(train_labels), likelihood, root, inv_root)

    @property
    @gpytorch.utils.memoize.cached(name="covar_cache")
    def covar_cache(self):
        train_train_covar = self.lik_train_train_covar
        train_train_covar_inv_root = linear_operator.to_dense(
            train_train_covar.root_inv_decomposition().root)
        return self._exact_predictive_covar_inv_quad_form_cache(
            train_train_covar_inv_root, self._last_test_train_covar
        ).float()

    @property
    @gpytorch.utils.memoize.cached(name="mean_cache")
    def mean_cache(self):
        mvn = self.likelihood(self.train_prior_dist, self.train_inputs)
        train_mean, train_train_covar = mvn.loc, mvn.lazy_covariance_matrix

        train_labels_offset = (self.train_labels - train_mean).unsqueeze(-1)
        mean_cache = train_train_covar.evaluate_kernel().solve(
            train_labels_offset).squeeze(-1)

        if gpytorch.settings.detach_test_caches.on():
            mean_cache = mean_cache.detach()

        if mean_cache.grad_fn is not None:
            wrapper = functools.partial(
                gpytorch.utils.memoize.clear_cache_hook, self)
            functools.update_wrapper(
                wrapper, gpytorch.utils.memoize.clear_cache_hook)
            mean_cache.grad_fn.register_hook(wrapper)

        return mean_cache.float()


@dataclass
class Cokgj_Parameters:
    """Pre-initialized hyperparameters for
    cokriging with joint model selection in pytorch.
    """

    likelihood: gpytorch.likelihoods.Likelihood = \
        gpytorch.likelihoods.GaussianLikelihood()
    mean: torch.nn.ModuleList = torch.nn.ModuleList([
        gpytorch.means.ZeroMean(),
        gpytorch.means.ZeroMean(),
    ])
    kernel: torch.nn.ModuleList = torch.nn.ModuleList([
        gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(
                ard_num_dims=1,
            )
        ),
        gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(
                ard_num_dims=1,
            )
        ),
    ])
    noise_fix: bool = False
    noise_lf_fix: bool = False
    noise_hf_fix: bool = False
    opt_algo: torch.optim.Optimizer = torch.optim.Adam
    opt_algo_kwargs: dict = field(default_factory=dict)
    verbose_training: bool = False
    training_iter: int = 50
    prediction_strategy: MultiFidelityPredictionStrategy = \
        MultiFidelityPredictionStrategy


class CokgjModel(MultifidelityGPModel):

    num_outputs = 1

    def __init__(self, train_x, train_y, likelihood, mean_module, covar_module):
        """PyTorch cokriging model with joint model selection (Cokgj) [1]

        [1] Marc C Kennedy and Anthony O’Hagan. “Predicting the output from a
        complex computer code when fast approximations are available”.
        In: Biometrika 87.1 (2000), pp. 1–13.

        Args:
            train_x (torch.tensor): Input training data
            train_y (torch.tensor): Output training data
            likelihood (gpytorch.likelihood.Likelihood): Likelihood function
            mean_module (gpytorch.means.Mean): Prior mean function
            covar_module (gpytorch.kernels.Kernel): Prior covariance function
        """
        super(CokgjModel, self).__init__(train_x, train_y, likelihood)
        self.train_x = train_x
        self.train_y = train_y
        self.likelihood = likelihood
        self.mean_module_list = mean_module
        self.covar_module_list = covar_module

        self.register_parameter(
            name="raw_noise_lf",
            parameter=torch.nn.Parameter(
                torch.nn.init.normal_(torch.zeros(1))
            ),
        )

        self.register_parameter(
            name="raw_noise_hf",
            parameter=torch.nn.Parameter(
                torch.nn.init.normal_(torch.zeros(1))
            ),
        )

        self.register_constraint("raw_noise_lf",
                                 gpytorch.constraints.Positive())

        self.register_constraint("raw_noise_hf",
                                 gpytorch.constraints.Positive())

        self.register_parameter(
            name="raw_rho",
            parameter=torch.nn.Parameter(
                torch.nn.init.normal_(torch.zeros(1))
            ),
        )

    @property
    def noise_lf(self):
        return self.raw_noise_lf_constraint.transform(self.raw_noise_lf)

    @property
    def noise_hf(self):
        return self.raw_noise_hf_constraint.transform(self.raw_noise_hf)

    @property
    def noise(self):
        return torch.cat([self.noise_lf, self.noise_hf])

    @property
    def rho(self):
        if hasattr(self, "raw_rho_constraint"):
            rho = self.raw_rho_constraint.transform(self.raw_rho)
        else:
            rho = self.raw_rho
        return rho

    def forward(self, x, x2=None):
        """Method to evaluate the Cokgj regression model.

        Args:
            x (List[torch.tensor]): design parameter by low-to-high fidelity
            x2 (List[torch.tensor], optional): design parameter by low-to-high
            fidelity. Defaults to None.

        Returns:
            gpytorch.distributions.MultivariateNormal: Predictive distribution
        """

        # print(self.noise.tolist())

        if x2 is None:
            # Construct mean vector and covariance matrix
            mean_x = self._construct_mean_module(x)
            covar_x = self._construct_covar_module(x)

        else:
            # Construct concatenated mean vector and
            # "Kronecker"-style covariance block matrix

            if len(x2[0]) == 0:
                x_tot = [torch.cat((x[0], x2[0])), torch.cat((x[1], x2[1]))]
                mean_x = self._construct_mean_module(x_tot)
                covar_x = self._construct_covar_module(x_tot)
            else:
                mean_x1 = self._construct_mean_module(x)
                mean_x2 = self._construct_mean_module(x2)
                mean_x = torch.cat([mean_x1, mean_x2])

                covar_x11 = self._construct_covar_module(x)
                covar_x12 = self._construct_covar_module(x, x2)
                covar_x22 = self._construct_covar_module(x2, x2)

                covar_x1 = linear_operator.operators.CatLinearOperator(
                    covar_x11, covar_x12, dim=1,
                )

                covar_x2 = linear_operator.operators.CatLinearOperator(
                    covar_x12.T.float(), covar_x22, dim=1,
                )

                covar_x = linear_operator.operators.CatLinearOperator(
                    covar_x1, covar_x2, dim=0,
                )

        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

    def _construct_mean_module(self, x, x2=None):
        """Helper method to construct the Cokgj mean vector.

        Args:
            x (List[torch.tensor]): design parameter by low-to-high fidelity
            x2 (List[torch.tensor], optional): design parameter by low-to-high
            fidelity. Defaults to None.

        Returns:
            gpytorch.means.Mean: mean function
        """
        mean_x_list = []
        for mean_module, x_fid in zip(self.mean_module_list, x):
            mean_x_fid = mean_module(x_fid)
            mean_x_list.append(mean_x_fid)
            pass
        mean_x = torch.cat(mean_x_list)
        return mean_x

    def _construct_covar_module(self, x, x2=None):
        """Constructing the Cokgj covariance matrix [1]

        Args:
            x (List[torch.tensor]): design parameter by low-to-high fidelity
            x2 (List[torch.tensor], optional): design parameter by low-to-high
            fidelity. Defaults to None.

        Returns:
            gpytorch.kernels.Kernel: covariance function
        """

        if x2 is None:
            x2 = x

        cov_block_matrix = None
        for i, x_i in enumerate(x):
            cov_block_matrix_row = None
            for j, x_j in enumerate(x2):
                m = min(i, j)
                cov_matrix_i_j_total = 0
                for k in range(m + 1):
                    rho_prod_i = math.prod(self.rho[k:i])
                    rho_prod_j = math.prod(self.rho[k:j])
                    cov_i_j = self.covar_module_list[k](x_i, x_j)
                    if i == j and x_i.shape == x_j.shape:
                        cov_i_j += self.noise[k] ** 2 * \
                            linear_operator.operators.IdentityLinearOperator(
                            diag_shape=x_i.shape[0])
                    cov_matrix_i_j = rho_prod_i * rho_prod_j * cov_i_j
                    cov_matrix_i_j_total += cov_matrix_i_j

                if cov_block_matrix_row is None:
                    cov_block_matrix_row = cov_matrix_i_j_total
                else:
                    cov_block_matrix_row = \
                        linear_operator.operators.CatLinearOperator(
                            cov_block_matrix_row, cov_matrix_i_j_total, dim=1
                        )

            if cov_block_matrix is None:
                cov_block_matrix = cov_block_matrix_row
            else:
                cov_block_matrix = linear_operator.operators.CatLinearOperator(
                    cov_block_matrix, cov_block_matrix_row, dim=0,
                )

        return cov_block_matrix


class Cokgj(TorchGPRegressor):
    def __init__(
        self,
        regressor=CokgjModel,
        parameter=Cokgj_Parameters(),
        train_data=None,
        design=None,
    ):
        """Wrapper to combine regression model with parameter.

        Args:
            regressor (CokgjModel): The regression model.
            parameter (Cokgj_Parameters): The parameter.
            train_data (f3dasm.design.experimentdata.ExperimentData):
                GP training data. Defaults to None.
            design (f3dasm.design.Domain): The design domain which provides
                the training data.
        """
        super().__init__(
            parameter=parameter,
            regressor=regressor,
            train_data=train_data,
            design=design,
        )

    def _data_to_x_y(self):
        """Helper class to extract torch.tensor training data from
        f3dasm.experiment.ExperimentData

        Returns:
            (torch.tensor, torch.tensor): input and output training data
        """
        train_x_list = []
        train_y_list = []
        for train_data_fid in self.train_data:
            train_x = torch.tensor(train_data_fid.get_input_data().values)
            train_y = torch.tensor(
                train_data_fid.get_output_data().values
            ).flatten()

            train_x_list.append(train_x)
            train_y_list.append(train_y)
        return train_x_list, train_y_list


class IndexKernel_MFB(gpytorch.kernels.IndexKernel):

    def __init__(self, num_tasks: int, rank: int = 1, prior: Prior = None, var_constraint: Interval = None, **kwargs):
        super().__init__(num_tasks, rank, prior, var_constraint, **kwargs)

        self.register_parameter(
            name="raw_covar_factor",
            parameter=torch.nn.Parameter(
                torch.randn(*self.batch_shape, num_tasks, rank)
            )
        )

    @property
    def covar_factor(self):
        return self.raw_covar_factor_constraint.transform(self.raw_covar_factor)


@dataclass
class MultitaskGPR_Parameters:
    """Pre-initialized hyperparameters for
    mult-task Gaussian process regression in PyTorch"""

    likelihood: gpytorch.likelihoods.Likelihood = \
        gpytorch.likelihoods.GaussianLikelihood()
    mean: gpytorch.means.Mean or List[gpytorch.means.Mean] = \
        gpytorch.means.ZeroMean(
    )
    kernel: gpytorch.kernels.Kernel or List[gpytorch.kernels.Kernel] = \
        gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel())
    noise_fix: bool = False
    noise_lf_fix: bool = False
    noise_hf_fix: bool = False
    opt_algo: torch.optim.Optimizer = torch.optim.Adam
    opt_algo_kwargs: dict = field(default_factory=dict)
    verbose_training: bool = False
    training_iter: int = 50
    prediction_strategy: MultiFidelityPredictionStrategy = \
        MultiFidelityPredictionStrategy


class MultitaskGPModel(MultifidelityGPModel):

    num_outputs = 1

    def __init__(
            self, train_x, train_y, likelihood, mean_module, covar_module
    ):
        """PyTorch multi-task Gaussian process regression [2]

        Args:
            train_x (torch.tensor): Input training data
            train_y (torch.tensor): Output training data
            likelihood (gpytorch.likelihood.Likelihood): Likelihood function
            mean_module (gpytorch.means.Mean): Prior mean function
            covar_module (gpytorch.kernels.Kernel): Prior covariance function
        """
        super(MultitaskGPModel, self).__init__(train_x, train_y, likelihood)
        self.train_x = train_x
        self.train_y = train_y
        self.mean_module = mean_module
        self.covar_module = covar_module

        # We learn an IndexKernel for 2 tasks
        # (so we'll actually learn 2x2=4 tasks with correlations)
        # self.task_covar_module = gpytorch.kernels.IndexKernel(
        self.task_covar_module = IndexKernel_MFB(
            num_tasks=2, rank=1
        )

        self.task_covar_module.register_constraint(
            'raw_var',
            gpytorch.constraints.Interval(1e-6, 1.1e-6)
        )

        self.register_parameter(
            name="raw_noise_lf",
            parameter=torch.nn.Parameter(
                torch.nn.init.normal_(torch.zeros(1))
            ),
        )

        self.register_parameter(
            name="raw_noise_hf",
            parameter=torch.nn.Parameter(
                torch.nn.init.normal_(torch.zeros(1))
            ),
        )

        self.register_constraint("raw_noise_lf",
                                 gpytorch.constraints.Positive())

        self.register_constraint("raw_noise_hf",
                                 gpytorch.constraints.Positive())

    @property
    def noise_lf(self):
        return self.raw_noise_lf_constraint.transform(self.raw_noise_lf)

    @property
    def noise_hf(self):
        return self.raw_noise_hf_constraint.transform(self.raw_noise_hf)

    @property
    def noise(self):
        return torch.cat([self.noise_lf, self.noise_hf])

    def forward(self, x, x2=None):
        """Method to evaluate the MultitaskGPModel regression model.

        Args:
            x (List[torch.tensor]): design parameter by low-to-high fidelity
            x2 (List[torch.tensor], optional): design parameter by low-to-high
            fidelity. Defaults to None.

        Returns:
            gpytorch.distributions.MultivariateNormal: Predictive distribution
        """

        # Concatenate task index (i) and space (x) inputs
        i = []
        noise_vectors = []
        for k, x_k in enumerate(x):
            i.append(k * torch.ones(len(x_k), 1))
            noise_vectors.append(self.noise[k] * torch.ones(len(x_k)))

        i = torch.cat(i)
        x = torch.cat(x)
        noise_vectors = torch.cat(noise_vectors)

        if x2 is not None:
            i2 = []
            noise_vectors2 = []
            for k, x_k in enumerate(x2):
                i2.append(k * torch.ones(len(x_k), 1))
                noise_vectors2.append(self.noise[k] * torch.ones(len(x_k)))

            i2 = torch.cat(i2)
            x2 = torch.cat(x2)
            noise_vectors2 = torch.cat(noise_vectors2)

            i = torch.cat([i, i2])
            x = torch.cat([x, x2])
            noise_vectors = torch.cat([noise_vectors, noise_vectors2])

        mean_x = self.mean_module(x)

        # Get input-input covariance
        covar_x = self.covar_module(x)
        # Get task-task covariance
        covar_i = self.task_covar_module(i)
        # Multiply the two together to get the covariance we want
        covar = covar_x.mul(covar_i)

        noise_matrix = noise_vectors.diag()
        covar += noise_matrix

        return gpytorch.distributions.MultivariateNormal(mean_x, covar)


class MultitaskGPR(TorchGPRegressor):
    def __init__(
        self,
        regressor=MultitaskGPModel,
        parameter=MultitaskGPR_Parameters(),
        train_data=None,
        design=None,
    ):
        """_summary_

        Args:
            regressor (CokgjModel): The regression model.
            parameter (Cokgj_Parameters): The parameter.
            train_data (f3dasm.design.experimentdata.ExperimentData):
                GP training data. Defaults to None.
            design (f3dasm.design.Domain): The design domain which provides
                the training data.
        """
        super().__init__(
            train_data=train_data,
            regressor=regressor,
            parameter=parameter,
            design=design,
        )

        self.regressor = regressor

    def _data_to_x_y(self):
        """Helper class to extract torch.tensor training data from
        f3dasm.experiment.ExperimentData

        Returns:
            (torch.tensor, torch.tensor): input and output training data
        """
        train_x_list = []
        train_y_list = []
        for train_data_fid in self.train_data:
            train_x = torch.tensor(train_data_fid.get_input_data().values)
            train_y = torch.tensor(
                train_data_fid.get_output_data().values
            ).flatten()

            train_x_list.append(train_x)
            train_y_list.append(train_y)
        return train_x_list, train_y_list


@dataclass
class Cokgd_Parameters:
    """Pre-initialized hyperparameters for
    cokriging with joint model selection in pytorch.
    """

    likelihood: gpytorch.likelihoods.Likelihood = \
        gpytorch.likelihoods.GaussianLikelihood()
    mean: gpytorch.means.Mean or List[gpytorch.means.Mean] = \
        gpytorch.means.ZeroMean(
    )
    kernel: gpytorch.kernels.Kernel or List[gpytorch.kernels.Kernel] = \
        gpytorch.kernels.ScaleKernel(
        gpytorch.kernels.RBFKernel())
    noise_fix: bool = False
    opt_algo: torch.optim.Optimizer = torch.optim.Adam
    opt_algo_kwargs: dict = field(default_factory=dict)
    verbose_training: bool = False
    training_iter: int = 50
    prediction_strategy: MultiFidelityPredictionStrategy = \
        MultiFidelityPredictionStrategy


class CokgdModel():
    num_outputs = 1

    def __init__(self, train_x, train_y, likelihood, mean_module, covar_module,
                 rho=[1.0], noise=[0., 0.]):
        """PyTorch cokriging model with disjoint model selection (Cokgd) [1]

        [1] ...

        Args:
            train_x (torch.tensor): Input training data
            train_y (torch.tensor): Output training data
            likelihood (gpytorch.likelihood.Likelihood): Likelihood function
            mean_module (gpytorch.means.Mean): Prior mean function
            covar_module (gpytorch.kernels.Kernel): Prior covariance function
            rho (list, optional): Scaling parameter. Defaults to [1.0].
            noise (list, optional): Noise parameter. Defaults to [0., 0.].
        """
        self.train_x = train_x
        self.train_y = train_y
        self.likelihood = likelihood
        self.mean_module_list = mean_module
        self.covar_module_list = covar_module
        self.noise = noise
        self.rho = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, x2=None):
        """Method to evaluate the Cokgj regression model.

        Args:
            x (List[torch.tensor]): design parameter by low-to-high fidelity
            x2 (List[torch.tensor], optional): design parameter by low-to-high
            fidelity. Defaults to None.

        Returns:
            gpytorch.distributions.MultivariateNormal: Predictive distribution
        """
        dist_list = []

        for fid, x_fid in enumerate(x):
            mean_x_fid = self.mean_module_list[fid](x_fid)
            covar_x_fid = self.covar_module_list[fid](x_fid)
            dist_fid = gpytorch.distributions.MultivariateNormal(
                mean_x_fid, covar_x_fid)
            dist_list.append(dist_fid)

        return dist_list


class Cokgd(TorchGPRegressor):
    def __init__(
        self,
        regressor=CokgdModel,
        parameter=Cokgd_Parameters(),
        train_data=None,
        design=None,
    ):
        """_summary_

        Args:
            regressor (CokgjModel): The regression model.
            parameter (Cokgj_Parameters): The parameter.
            train_data (f3dasm.design.experimentdata.ExperimentData):
                GP training data. Defaults to None.
            design (f3dasm.design.Domain): The design domain which provides
                the training data.
        """
        super().__init__(
            train_data=train_data,
            regressor=regressor,
            parameter=parameter,
            design=design,
        )

        self.regressor = regressor

    def _data_to_x_y(self):
        """Helper class to extract torch.tensor training data from
        f3dasm.experiment.ExperimentData

        Returns:
            (torch.tensor, torch.tensor): input and output training data
        """
        train_x_list = []
        train_y_list = []
        for train_data_fid in self.train_data:
            train_x = torch.tensor(train_data_fid.get_input_data().values)
            train_y = torch.tensor(
                train_data_fid.get_output_data().values
            ).flatten()

            train_x_list.append(train_x)
            train_y_list.append(train_y)
        return train_x_list, train_y_list

    def train(self) -> Surrogate:
        models = []

        for fid in range(len(self.train_x)):

            if fid == 0:
                noise_fix = self.parameter.noise_fix
                # noise_fix = False
            else:
                noise_fix = True

            parameter_fid = Sogpr_Parameters(
                kernel=self.parameter.kernel[fid],
                # noise_fix=self.parameter.noise_fix,
                noise_fix=noise_fix,
                opt_algo_kwargs=self.parameter.opt_algo_kwargs,
                training_iter=self.parameter.training_iter,
            )

            regressor = Sogpr(
                train_data=self.train_data[fid],
                parameter=parameter_fid,
            )

            surrogate = regressor.train()
            models.append(surrogate.model)

        self.surrogate = CokgdSurrogate(
            model=models, train_x=self.train_x, train_y=self.train_y
        )

        return self.surrogate


@dataclass
class CokgdSurrogate(Surrogate):
    """
    Adapter of the Surrogate class for PyTorch models.

    Parameters
    ----------
    parameter : Any
        Any parameter data class in mfb.machinelearning.gpr
    model : Any
        Any mfb.machinelearning.gpr model corresponding to the parameter
    """

    parameter: Any = None
    model: Any = None
    train_x: Any = None
    train_y: Any = None

    def predict(
        self,
        test_x,
        scalers,
    ):
        """
        Prediction at design space element of a trained
        Gaussian process surrogate model.

        Parameters
        ----------
        test_x : torch.Tensor
            Tensor indicating the desired prediction input.

        Returns
        -------
        observed_pred : 
            gpytorch.distributions.multivariate_normal.MultivariateNormal
            The predictive PyTorch multivariate normal distribution.
        """

        mean_fid = None
        covar_fid = None
        observed_preds = []
        # train_ys_unscaled = []
        train_inference_outputs = []
        test_inference_outputs = []

        for fid, model_fid in enumerate(self.model):
            # Get into evaluation (predictive posterior) mode
            model_fid.eval()
            model_fid.likelihood.eval()

            # Make predictions by feeding model through likelihood
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                observed_pred_fid: gpytorch.distributions.\
                    multivariate_normal.MultivariateNormal = model_fid.likelihood(
                        model_fid(test_x)
                    )
                test_inference_output = observed_pred_fid.mean
                train_inference_output = model_fid.likelihood(
                    model_fid(self.train_x[fid].to(torch.float32))).mean

            train_inference_outputs.append(train_inference_output)
            test_inference_outputs.append(test_inference_output)

            if fid == 0:
                mean_fid = observed_pred_fid.mean
                covar_fid = observed_pred_fid.covariance_matrix
            else:
                # rho = 1.  # Valid assumption for noisy problems with constant bias only.
                rho_test = test_inference_outputs[1] / \
                    test_inference_outputs[0]
                # rho_test = torch.tensor(scalers[1].inverse_transform(
                #     test_inference_outputs[1][:, None]) / scalers[0].inverse_transform(test_inference_outputs[0][:, None])).flatten()
                rho_train = train_inference_outputs[1] / \
                    train_inference_outputs[0][:len(self.train_y[fid])]
                # rho_train = torch.tensor(scalers[1].inverse_transform(train_inference_outputs[1][:, None]) /
                #                          scalers[0].inverse_transform(
                #     train_inference_outputs[0][:len(self.train_y[fid])][:, None])).flatten()
                mean_fid = rho_test * mean_fid + torch.matmul(
                    model_fid.covar_module(test_x, self.train_x[fid]).float(),
                    torch.linalg.solve(
                        model_fid.covar_module(
                            self.train_x[fid], self.train_x[fid]
                        ),
                        (self.train_y[fid] - rho_train *
                         self.train_y[fid - 1][:len(self.train_y[fid])])
                        # (torch.tensor(scalers[fid].inverse_transform(self.train_y[fid][:, None])).flatten() - rho_train *
                        #  torch.tensor(scalers[fid - 1].inverse_transform(self.train_y[fid - 1][:len(self.train_y[fid])][:, None])).flatten())
                    ).float()
                ).flatten()
                covar_fid = rho_test ** 2 * covar_fid + model_fid.covar_module(test_x, test_x).float() + \
                    torch.matmul(
                    model_fid.covar_module(test_x, self.train_x[fid]).float(),
                    torch.linalg.solve(model_fid.covar_module(self.train_x[fid], self.train_x[fid]).evaluate(
                    ), model_fid.covar_module(self.train_x[fid], test_x).evaluate()).float()
                )
                observed_pred_fid = gpytorch.distributions.multivariate_normal.MultivariateNormal(
                    mean=mean_fid, covariance_matrix=covar_fid)

            observed_preds.append(observed_pred_fid)

        return observed_preds
