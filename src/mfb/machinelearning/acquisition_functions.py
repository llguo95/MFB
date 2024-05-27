"""Acquisition functions for Bayesian optimization

In case you would like to implement your own acquisition function,
it generally requires the following elements:

- A `__call__` function which provides all calculations necessary to go from an
input X to its acquisition value. Typically, this requires manipulating the
posterior distribution of a GP.
- A data class containing the hyperparameters of the acquisition function to be
implemented. (optional)
"""

#                                                                       Modules
# =============================================================================

# Standard
from typing import Any, Union
from scipy.stats import norm

import torch
import botorch
import gpytorch

from botorch.utils.probability.utils import ndtr as Phi

from .gpr import ExactGPModel

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'botorch authors']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


class Acquisition:  # TODO: implement class
    pass


class UpperConfidenceBound(Acquisition):
    r"""Single-outcome Upper Confidence Bound (UCB).

    [This version of UCB was adapted from botorch to handle gpytorch models.
    For more information, consult the original botorch documentation below.]

    Analytic upper confidence bound that comprises of the posterior mean plus
    an additional term: the posterior standard deviation weighted by a
    trade-off parameter, `beta`. Only supports the case of `q=1` (i.e. greedy,
    non-batch selection of design points). The model must be single-outcome.

    `UCB(x) = mu(x) + sqrt(beta) * sigma(x)`, where `mu` and `sigma` are the
    posterior mean and standard deviation, respectively.

    Example:
        >>> model = SingleTaskGP(train_X, train_Y)
        >>> UCB = UpperConfidenceBound(model, beta=0.2)
        >>> ucb = UCB(test_X)
    """

    def __init__(
        self,
        model: botorch.models.model.Model,
        beta: Union[float, torch.Tensor],
        maximize: bool = True,
        **kwargs,
    ) -> None:
        r"""Single-outcome Upper Confidence Bound.

        Args:
            model: A fitted single-outcome GP model (must be in batch mode if
                candidate sets X will be)
            beta: Either a scalar or a one-dim tensor with `b` elements
                (batch mode) representing the trade-off parameter between
                mean and covariance
            maximize: If True, consider the problem a maximization problem.
        """
        self.maximize = maximize
        if not torch.is_tensor(beta):
            beta = torch.tensor(beta)
        self.model = model
        self.beta = beta

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the Upper Confidence Bound on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Upper Confidence Bound values at
            the given design points `X`.
        """

        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()

        with gpytorch.settings.fast_pred_var():
            observed_pred = self.model.likelihood(
                self.model(X[None, :].to(torch.float32)))

        mean = observed_pred.mean
        variance = observed_pred.variance

        # delta = (self.beta.expand_as(mean) * variance).sqrt()
        delta = self.beta * variance.abs().sqrt()

        if self.maximize:
            res = (mean + delta).flatten()
        else:
            res = (-mean + delta).flatten()

        # res = -mean

        return res


class ExpectedImprovement(Acquisition):
    r"""Single-outcome Expected Improvement (EI).

    [This version of EI was adapted from botorch to handle gpytorch models.
    For more information, consult the original botorch documentation below.]

    Computes classic Expected Improvement over the current best observed value,
    using the analytic formula for a Normal posterior distribution. Unlike the
    MC-based acquisition functions, this relies on the posterior at single test
    point being Gaussian (and require the posterior to implement `mean` and
    `variance` properties). Only supports the case of `q=1`. The model must be
    single-outcome.

    `EI(x) = E(max(y - best_f, 0)), y ~ f(x)`

    Example:
        >>> model = SingleTaskGP(train_X, train_Y)
        >>> EI = ExpectedImprovement(model, best_f=0.2)
        >>> ei = EI(test_X)
    """

    def __init__(
        self,
        model: botorch.models.model.Model,
        best_f: Union[float, torch.Tensor],
        beta: float = 0,
        maximize: bool = True,
        surrogate_list=None,
        log=False,
        **kwargs,
    ) -> None:
        r"""Single-outcome Expected Improvement (analytic).

        Args:
            model: A fitted single-outcome model.
            best_f: Either a scalar or a `b`-dim Tensor (batch mode)
            representing the best function value observed so far
            (assumed noiseless).
            maximize: If True, consider the problem a maximization problem.
        """
        self.maximize = maximize
        if not torch.is_tensor(best_f):
            best_f = torch.tensor(best_f)
        # self.register_buffer("best_f", best_f)
        self.model = model
        self.best_f = best_f
        self.beta = beta
        self.surrogate_list = surrogate_list
        self.log = log

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate Expected Improvement on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.
                Expected Improvement is computed for each point individually,
                i.e., what is considered are the marginal posteriors, not the
                joint.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Expected Improvement values at the
            given design points `X`.
        """

        if self.surrogate_list is not None:
            means = []
            variances = []
            for surrogate in self.surrogate_list:
                # Get into evaluation (predictive posterior) mode
                surrogate.model.eval()
                surrogate.model.likelihood.eval()
                with gpytorch.settings.fast_pred_var():
                    observed_pred = surrogate.model.likelihood(
                        surrogate.model(X[None, :].to(torch.float32)))
                pred_mean = observed_pred.mean
                # if not self.maximize:
                #     pred_mean = -pred_mean
                pred_variance = observed_pred.variance
                means.append(pred_mean)
                variances.append(pred_variance)

            mean = torch.mean(torch.stack(means), axis=0)
            variance = torch.mean(torch.stack(
                means) ** 2 + torch.stack(variances), axis=0) - mean ** 2

            sigma = variance.abs().sqrt()

        else:
            # Get into evaluation (predictive posterior) mode
            self.model.eval()
            self.model.likelihood.eval()

            with gpytorch.settings.fast_pred_var():
                observed_pred = self.model.likelihood(
                    self.model(X[None, :].to(torch.float32)))

            mean = observed_pred.mean

            # if not self.maximize:
            #     mean = -mean

            sigma = observed_pred.variance.abs().sqrt()

        u = (mean - self.best_f.expand_as(mean) - self.beta) / sigma
        if not self.maximize:
            u = -u

        if self.log:
            ei = botorch.acquisition.analytic._log_ei_helper(u) + sigma.log()
            # ei = logh(u) + torch.log(sigma)
            # ei = torch.exp(logh(u)) * sigma
        else:
            normal = torch.distributions.Normal(
                torch.zeros_like(u), torch.ones_like(u))
            ucdf = normal.cdf(u)
            updf = torch.exp(normal.log_prob(u))
            ei = sigma * (updf + u * ucdf)
            # ei = torch.log(ei + 1e-6)
        return ei


class ProbabilityOfImprovement():
    r"""Single-outcome Probability of Improvement (PI).

    [This version of PI was adapted from botorch to handle gpytorch models.
    For more information, consult the original botorch documentation below.]

    Probability of improvement over the current best observed value, computed
    using the analytic formula under a Normal posterior distribution. Only
    supports the case of q=1. Requires the posterior to be Gaussian. The model
    must be single-outcome.

    `PI(x) = P(y >= best_f), y ~ f(x)`

    Example:
        >>> model = SingleTaskGP(train_X, train_Y)
        >>> PI = ProbabilityOfImprovement(model, best_f=0.2)
        >>> pi = PI(test_X)
    """

    def __init__(
        self,
        model: botorch.models.model.Model,
        best_f: Union[float, torch.Tensor],
        beta: None = 0,
        maximize: bool = True,
        log=False,
        **kwargs
    ):
        r"""Single-outcome Probability of Improvement.

        Args:
            model: A fitted single-outcome model.
            best_f: Either a scalar or a `b`-dim Tensor (batch mode)
            representing the best function value observed so far
            (assumed noiseless).
            maximize: If True, consider the problem a maximization problem.
        """
        # self.register_buffer("best_f", torch.as_tensor(best_f))
        self.maximize = maximize
        self.model = model
        self.best_f = best_f
        self.beta = beta
        self.log = log

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the Probability of Improvement on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Probability of Improvement values
            at the given design points `X`.
        """

        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()
        with gpytorch.settings.fast_pred_var():
            observed_pred = self.model.likelihood(
                self.model(X[None, :].to(torch.float32)))

        mean = observed_pred.mean
        sigma = observed_pred.variance.abs().sqrt()
        u = _scaled_improvement(mean - self.beta, sigma,
                                self.best_f, self.maximize)

        if self.log:
            res = botorch.acquisition.analytic.log_Phi(u)
        else:
            res = Phi(u)
        return res


class ThompsonSampling():
    r"""Single-outcome Thompson Sampling (TS).

    Thompson Sampling. Only
    supports the case of q=1. Requires the posterior to be Gaussian. The model
    must be single-outcome.

    `[FORMULA GOES HERE]`

    Example:
        >>> [EXAMPLE GOES HERE]
    """

    def __init__(
        self,
        model: botorch.models.model.Model,
        best_f: Union[float, torch.Tensor],
        beta: None = 0,
        maximize: bool = True,
        seed: int = 0,
        **kwargs
    ):
        r"""Single-outcome Probability of Improvement.

        Args:
            model: A fitted single-outcome model.
            best_f: Either a scalar or a `b`-dim Tensor (batch mode)
            representing the best function value observed so far
            (assumed noiseless).
            maximize: If True, consider the problem a maximization problem.
        """
        # self.register_buffer("best_f", torch.as_tensor(best_f))
        self.maximize = maximize
        self.model = model
        self.best_f = best_f
        self.beta = beta
        self.seed = seed

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate the Probability of Improvement on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Probability of Improvement values
            at the given design points `X`.
        """

        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()
        with gpytorch.settings.fast_pred_var():
            observed_pred = self.model.likelihood(
                self.model(X[None, :].to(torch.float32)))
        torch.manual_seed(seed=self.seed)
        res = observed_pred.rsample()
        if torch.isnan(res):
            res = observed_pred.mean
        if not self.maximize:
            res = -res
        return res


class MeanStdCombination(Acquisition):

    def __init__(
        self,
        model: botorch.models.model.Model,
        mean_weight: torch.Tensor,
        std_weight: torch.Tensor,
        maximize: bool = True,
        **kwargs,
    ) -> None:
        r"""Single-outcome Mean-Standard Deviation Combination.

        Args:
            model: A fitted single-outcome GP model (must be in batch mode if
                candidate sets X will be)
            stagnation: Positive number indicating the cost expended since the previous improvement.
            unit_map: Maps the stagnation parameter into the unit interval.
            maximize: If True, consider the problem a maximization problem.
        """
        self.maximize = maximize
        self.model = model
        self.mean_weight = mean_weight
        self.std_weight = std_weight

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate Mean-Standard deviation Combination on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Upper Confidence Bound values at
            the given design points `X`.
        """
        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()

        with gpytorch.settings.fast_pred_var():
            observed_pred = self.model.likelihood(
                self.model(X[None, :].to(torch.float32)))

        mean = observed_pred.mean

        if not self.maximize:
            mean = -mean

        variance = observed_pred.variance

        res = self.mean_weight * mean + self.std_weight * variance.abs().sqrt()

        return res.flatten()


class MeanStdAcqCombination(Acquisition):

    def __init__(
        self,
        model: botorch.models.model.Model,
        base_acq: Any,
        mean_weight: torch.Tensor,
        std_weight: torch.Tensor,
        acq_weight: torch.Tensor,
        maximize: bool = True,
        **kwargs,
    ) -> None:
        r"""Single-outcome Mean-Standard Deviation Combination.

        Args:
            model: A fitted single-outcome GP model (must be in batch mode if
                candidate sets X will be)
            stagnation: Positive number indicating the cost expended since the previous improvement.
            unit_map: Maps the stagnation parameter into the unit interval.
            maximize: If True, consider the problem a maximization problem.
        """
        self.maximize = maximize
        self.model = model
        self.base_acq = base_acq
        self.mean_weight = mean_weight
        self.std_weight = std_weight
        self.acq_weight = acq_weight

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate Mean-Standard deviation Combination on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Upper Confidence Bound values at
            the given design points `X`.
        """
        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()

        with gpytorch.settings.fast_pred_var():
            observed_pred = self.model.likelihood(
                self.model(X[None, :].to(torch.float32)))

        mean = observed_pred.mean

        if not self.maximize:
            mean = -mean

        variance = observed_pred.variance

        acq_value = self.base_acq(X)

        res = self.mean_weight * mean + self.std_weight * \
            variance.abs().sqrt() + self.acq_weight * acq_value

        return res.flatten()


class ImprovementInterpolation(Acquisition):
    r"""Single-outcome Improvement Interpolation (II).

    `II(x) = a * sigma(x) + (1 - a) * mu(x)`, where `mu` and `sigma` are the
    posterior mean and standard deviation, respectively.
    """

    def __init__(
        self,
        model: botorch.models.model.Model,
        stagnation: Any,
        unit_map: Any,
        maximize: bool = True,
        interpolation_weight=None,
        penalty=None,
        surrogate_list=None,
        **kwargs,
    ) -> None:
        r"""Single-outcome Improvement Interpolation.

        Args:
            model: A fitted single-outcome GP model (must be in batch mode if
                candidate sets X will be)
            stagnation: Positive number indicating the cost expended since the previous improvement.
            unit_map: Maps the stagnation parameter into the unit interval.
            maximize: If True, consider the problem a maximization problem.
        """
        self.maximize = maximize
        self.model = model
        self.stagnation = stagnation
        self.unit_map = unit_map
        self.interpolation_weight = interpolation_weight
        self.penalty = penalty
        self.surrogate_list = surrogate_list

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        r"""Evaluate Improvement Interpolation on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Upper Confidence Bound values at
            the given design points `X`.
        """

        if self.surrogate_list is not None:
            means = []
            variances = []
            for surrogate in self.surrogate_list:
                # Get into evaluation (predictive posterior) mode
                surrogate.model.eval()
                surrogate.model.likelihood.eval()
                with gpytorch.settings.fast_pred_var():
                    observed_pred = surrogate.model.likelihood(
                        surrogate.model(X[None, :].to(torch.float32)))
                pred_mean = observed_pred.mean
                if not self.maximize:
                    pred_mean = -pred_mean
                pred_variance = observed_pred.variance
                means.append(pred_mean)
                variances.append(pred_variance)

            mean = torch.mean(torch.stack(means), axis=0)
            variance = torch.mean(torch.stack(
                means) ** 2 + torch.stack(variances), axis=0) - mean ** 2

        else:
            # Get into evaluation (predictive posterior) mode
            self.model.eval()
            self.model.likelihood.eval()

            with gpytorch.settings.fast_pred_var():
                observed_pred = self.model.likelihood(
                    self.model(X[None, :].to(torch.float32)))

            mean = observed_pred.mean

            if not self.maximize:
                mean = -mean

            variance = observed_pred.variance

        interpolation_weight = self._calculate_interpolation_weight()

        res = interpolation_weight * variance.abs().sqrt() + \
            (1 - interpolation_weight) * mean

        return res.flatten()

    def _calculate_interpolation_weight(self):
        raw_interpolation_weight = self.unit_map(
            self.stagnation / self.penalty
        )
        interpolation_weight = 1 - 0.95 * \
            (1 - raw_interpolation_weight)  # minimum explorativeness of 5%

        self.interpolation_weight = interpolation_weight

        return float(interpolation_weight)


def _scaled_improvement(
    mean: torch.Tensor, sigma: torch.Tensor,
    best_f: torch.Tensor, maximize: bool
) -> torch.Tensor:
    """Returns `u = (mean - best_f) / sigma`, -u if maximize == True."""
    u = (mean - best_f) / sigma
    return u if maximize else -u


class VFUpperConfidenceBound():
    """Variable-fidelity Upper Confidence Bound (VFUCB) [1].

    `UCB(x, fid) = omega_1 * mu_h(x)
    + omega_2 * cost_ratio(fid) * sigma(x, fid)`

    [1] Ping Jiang et al. “Variable-fidelity lower confidence bounding
    approach for engineering optimization problems with expensive simulations”.
    In: AIAA Journal 57.12 (2019), pp. 5416–5430

    """

    def __init__(
            self,
            model: Any,
            beta: Union[float, torch.Tensor],
            model_lf: ExactGPModel = None,
            maximize: bool = True,
            cr: float = 10,
            vf_weights=None,
            **kwargs,
    ) -> None:
        r"""Variable-fidelity Upper Confidence Bound.

        Args:
            model: A fitted single-outcome GP model (must be in batch mode if
                candidate sets X will be)
            beta: Either a scalar or a one-dim tensor with `b` elements
            (batch mode) representing the trade-off parameter between
            mean and covariance
            maximize: If True, consider the problem a maximization problem.
        """
        self.maximize = maximize
        if not torch.is_tensor(beta):
            beta = torch.tensor(beta)
        self.cr = cr
        self.vf_weights = vf_weights
        self.model = model
        self.model_lf = model_lf

    @botorch.utils.t_batch_mode_transform(expected_q=1)
    def __call__(self, X: torch.Tensor, fid: int) -> torch.Tensor:
        r"""Evaluate the Variable-fidelity Upper Confidence Bound on the
        candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Upper Confidence Bound values at
            the given design points `X`.
        """

        self.model.eval()
        self.model.likelihood.eval()

        with gpytorch.settings.fast_pred_var():
            # Predictive distribution for high-fidelity model
            observed_pred_high = self.model(
                [torch.empty(0, X.shape[-1]), X[0]])

            # Predictive distribution for low-fidelity model
            if self.model_lf is None:
                observed_pred_low = self.model(
                    [X[0], torch.empty(0, X.shape[-1])])
            else:
                observed_pred_low = self.model_lf(X[0])

        mean_high = observed_pred_high.mean
        variance_low = observed_pred_low.variance
        variance_high = observed_pred_high.variance

        # Calculating the appropriate standard deviation and cost ratio
        if fid == 0:
            sigma = torch.sqrt(variance_low)
            CR = torch.tensor(self.cr)
        else:
            sigma = torch.sqrt(variance_low + variance_high)
            CR = torch.tensor(1.)

        # Calculating weights
        omega_1, omega_2 = self.vf_weights

        if self.maximize:
            res = omega_1 * mean_high + omega_2 * sigma * CR
        else:
            res = -omega_1 * mean_high + omega_2 * sigma * CR

        return res.flatten()


class VFExpectedImprovement():
    """Zhang 2018 Variable-fidelity expected improvement method for efficient global
    optimization of expensive functions (eq. 8)
    """

    def __init__(
        self,
        model: Any,
        beta: Union[float, torch.Tensor],
        model_lf: ExactGPModel = None,
        maximize: bool = True,
        cr: float = 10,
        mean=None,
        var=None,
        best_f: Union[float, torch.Tensor] = None,
        log=False,
        fidelity_terms='CR_corr',
        **kwargs,
    ) -> None:
        self.maximize = maximize
        if not torch.is_tensor(beta):
            beta = torch.tensor(beta)
        self.cr = cr
        self.mean = mean
        self.var = var
        self.model = model
        self.model_lf = model_lf
        self.best_f = best_f
        self.log = log
        self.fidelity_terms = fidelity_terms

    def __call__(self, X: torch.Tensor, fid: int) -> torch.Tensor:
        r"""Evaluate Expected Improvement on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.
                Expected Improvement is computed for each point individually,
                i.e., what is considered are the marginal posteriors, not the
                joint.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Expected Improvement values at the
            given design points `X`.
        """

        if len(X.shape) == 3:
            X = X[0]

        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()
        with gpytorch.settings.fast_pred_var():
            # Predictive distribution for high-fidelity model
            observed_pred_high = self.model(
                [torch.empty(0, X.shape[-1]), X])
            observed_pred_low = self.model(
                [X, torch.empty(0, X.shape[-1])])

        mean_high = observed_pred_high.mean
        variance_high = observed_pred_high.variance
        mean_low = observed_pred_low.mean
        variance_low = observed_pred_low.variance

        if fid == 0:
            # sigma = torch.sqrt(variance_low)
            sigma = observed_pred_low.stddev.abs()
            CR = torch.tensor(self.cr)
            # torch.manual_seed(123)
            mean_samples_high = observed_pred_high.sample(torch.Size([500]))
            if mean_samples_high.isnan().any().item():
                mean_samples_high = observed_pred_high.mean * \
                    torch.ones(mean_samples_high.shape) + \
                    torch.randn(mean_samples_high.shape) * 1e-3
            mean_samples_low = observed_pred_low.sample(torch.Size([500]))
            cross_fidelity_covariance = torch.mean(
                (mean_samples_high - mean_high)
                * (mean_samples_low - mean_low)
            )
            cross_fidelity_abs_correlation = cross_fidelity_covariance.abs(
            ) / torch.sqrt(variance_high.abs() * variance_low.abs())
            print(cross_fidelity_abs_correlation.item())
        else:
            # sigma = torch.sqrt(variance_low + variance_high)
            sigma = observed_pred_high.stddev.abs()
            CR = torch.tensor(1.)
            cross_fidelity_abs_correlation = torch.tensor(1.)

        u = (mean_high - self.best_f[-1]) / sigma
        if not self.maximize:
            u = -u

        if self.log:
            ei = botorch.acquisition.analytic._log_ei_helper(u)
            # + sigma.log()
        else:
            normal = torch.distributions.Normal(
                torch.zeros_like(u), torch.ones_like(u))
            ucdf = normal.cdf(u)
            updf = torch.exp(normal.log_prob(u))
            ei = sigma * (updf + u * ucdf)

        res = ei

        if self.log:
            if self.fidelity_terms == 'CR':
                res = ei + CR.log()
            elif self.fidelity_terms == 'CR_corr':
                res = ei + CR.log() + cross_fidelity_abs_correlation.log()
        else:
            if self.fidelity_terms == 'CR':
                res = ei * CR
            elif self.fidelity_terms == 'CR_corr':
                res = ei * CR * cross_fidelity_abs_correlation

        return res


class VFProbabilityOfImprovement():
    def __init__(
        self,
        model: Any,
        beta: Union[float, torch.Tensor],
        model_lf: ExactGPModel = None,
        maximize: bool = True,
        cr: float = 10,
        mean=None,
        var=None,
        best_f: Union[float, torch.Tensor] = None,
        log=False,
        fidelity_terms='CR_corr',
        **kwargs,
    ) -> None:
        self.maximize = maximize
        if not torch.is_tensor(beta):
            beta = torch.tensor(beta)
        self.cr = cr
        self.mean = mean
        self.var = var
        self.model = model
        self.model_lf = model_lf
        self.best_f = best_f
        self.log = log
        self.fidelity_terms = fidelity_terms

    def __call__(self, X: torch.Tensor, fid: int) -> torch.Tensor:
        r"""Evaluate the Probability of Improvement on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Probability of Improvement values
            at the given design points `X`.
        """

        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()
        with gpytorch.settings.fast_pred_var():
            # Predictive distribution for high-fidelity model
            observed_pred_high = self.model(
                [torch.empty(0, X.shape[-1]), X])

            # Predictive distribution for low-fidelity model
            if self.model_lf is None:
                observed_pred_low = self.model(
                    [X, torch.empty(0, X.shape[-1])])
            else:
                observed_pred_low = self.model_lf(X)

        mean_high = observed_pred_high.mean
        mean_low = observed_pred_low.mean
        variance_low = observed_pred_low.variance
        variance_high = observed_pred_high.variance

        if fid == 0:
            sigma = observed_pred_low.stddev.abs()
            CR = torch.tensor(self.cr)
            # torch.manual_seed(123)
            mean_samples_high = observed_pred_high.sample(torch.Size([500]))
            if mean_samples_high.isnan().any().item():
                mean_samples_high = observed_pred_high.mean * \
                    torch.ones(mean_samples_high.shape) + \
                    torch.randn(mean_samples_high.shape) * 1e-3
            mean_samples_low = observed_pred_low.sample(torch.Size([500]))
            cross_fidelity_covariance = torch.mean(
                (mean_samples_high - mean_high)
                * (mean_samples_low - mean_low)
            )
            cross_fidelity_abs_correlation = cross_fidelity_covariance.abs() / \
                torch.sqrt(variance_high.abs() * variance_low.abs())
        else:
            sigma = observed_pred_high.stddev.abs()
            CR = torch.tensor(1.)
            cross_fidelity_abs_correlation = torch.tensor(1.)

        u = (mean_high - self.best_f[-1]) / sigma
        if not self.maximize:
            u = -u

        # std_high = variance_high.abs().sqrt()
        # u = _scaled_improvement(mean_high, std_high,
        #                         self.best_f[-1], self.maximize)

        if self.log:
            raw_pi = botorch.acquisition.analytic.log_Phi(u)
        else:
            raw_pi = Phi(u)

        res = raw_pi

        if self.log:
            if self.fidelity_terms == 'CR':
                res = raw_pi + CR.log()
            elif self.fidelity_terms == 'CR_corr':
                res = raw_pi + CR.log() + cross_fidelity_abs_correlation.log()
        else:
            if self.fidelity_terms == 'CR':
                res = raw_pi * CR
            elif self.fidelity_terms == 'CR_corr':
                res = raw_pi * CR * cross_fidelity_abs_correlation

        return res


class VFImprovementInterpolation():
    def __init__(
        self,
        model: Any,
        model_lf: ExactGPModel,
        stagnation: Any,
        unit_map: Any,
        penalty=None,
        maximize: bool = True,
        cr: float = 10,
        **kwargs,
    ) -> None:
        self.maximize = maximize
        self.cr = cr
        self.model = model
        self.model_lf = model_lf
        self.stagnation = stagnation
        self.unit_map = unit_map
        self.penalty = penalty

    def __call__(self, X: torch.Tensor, fid: int) -> torch.Tensor:
        r"""Evaluate the Improvement Interpolation on the candidate set X.

        Args:
            X: A `(b1 x ... bk) x 1 x d`-dim
            batched tensor of `d`-dim design points.

        Returns:
            A `(b1 x ... bk)`-dim tensor of Improvement Interpolation values
            at the given design points `X`.
        """

        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            # Predictive distribution for high-fidelity model
            # observed_pred_high = self.model(
            #     [torch.empty(0, X.shape[-1]), X[0]])

            if len(X.shape) == 3:
                X = X[0]

            observed_pred_high = self.model(
                [torch.empty(0, X.shape[-1]), X])

            # Predictive distribution for low-fidelity model
            if self.model_lf is None:
                observed_pred_low = self.model(
                    [X, torch.empty(0, X.shape[-1])])
            else:
                observed_pred_low = self.model_lf(X.to(torch.float32))

        mean_high = observed_pred_high.mean
        mean_low = observed_pred_low.mean

        if not self.maximize:
            mean_high = -mean_high
            mean_low = -mean_low

        variance_low = observed_pred_low.variance
        variance_high = observed_pred_high.variance

        interpolation_weight = self._calculate_interpolation_weight(fid)

        if fid == 0:
            CR = torch.tensor(self.cr)
            variance_total = variance_low
            mean_total = 0 * mean_low

        else:
            CR = torch.tensor(1.)
            variance_total = variance_high + variance_low
            mean_total = interpolation_weight * mean_high + \
                (1 - interpolation_weight) * mean_low

        res = interpolation_weight * variance_total + \
            (1 - interpolation_weight) * mean_total

        if fid == 0:
            # res *= (1 - interpolation_weight) * CR
            res *= CR

        return res

    def _calculate_interpolation_weight(self, fid):
        raw_interpolation_weight = self.unit_map(
            self.stagnation[fid] / self.penalty[fid]
        )
        interpolation_weight = 1 - 0.95 * \
            (1 - raw_interpolation_weight)  # minimum explorativeness of 5%

        self.interpolation_weight = interpolation_weight

        return float(interpolation_weight)


# def logerfcx_1d(x):
#     if x < 0:
#         y = torch.log(torch.erfc(x))
#     else:
#         y = torch.log(torch.special.erfcx(x))
#     return y


# def log1mexp_1d(x):
#     if x > -torch.log(torch.tensor(2)):
#         y = torch.log(-torch.expm1(x))
#     else:
#         y = torch.log1p(-torch.exp(x))
#     return y


# def logh_1d(z):
#     dist = torch.distributions.normal.Normal(0, 1)
#     if z > -1:
#         y = torch.log(torch.exp(dist.log_prob(z)) + z * dist.cdf(z))
#     else:
#         y = -z * z / 2 - torch.log(torch.tensor(2 * torch.pi)) / 2 + log1mexp_1d(
#             logerfcx_1d(-z / torch.sqrt(torch.tensor(2))) * torch.abs(z) +
#             torch.log(torch.tensor(torch.pi / 2)) / 2
#         )
#     return y


# def logh(x):
#     if len(x.shape) == 1:
#         y = logh_1d(x)
#     else:
#         y = torch.stack([logh_1d(xi) for xi in x.flatten()])
#         # y = np.apply_along_axis(func1d=logh_1d, axis=1, arr=x)
#     return y
