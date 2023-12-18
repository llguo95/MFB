"""Adapter classes for PyTorch-based regressors and surogates
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
from typing import Any, List

# Third-party
import gpytorch
import torch
from f3dasm.design import ExperimentData

# Local
from ..regression import Regressor, Surrogate

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


@dataclass
class TorchGPSurrogate(Surrogate):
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

    def predict(
        self,
        test_x,
        **kwargs,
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
        # Get into evaluation (predictive posterior) mode
        self.model.eval()
        self.model.likelihood.eval()

        if self.parameter.prediction_strategy is not None:
            # Set custom prediction strategy for multi-fidelity methods
            self.model.prediction_strategy \
                = self.parameter.prediction_strategy(
                    train_inputs=self.model.train_x,
                    train_prior_dist=self.model.forward(self.model.train_x),
                    train_labels=self.model.train_y,
                    likelihood=self.parameter.likelihood,
                )

        # Make predictions by feeding model through likelihood
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            observed_pred: gpytorch.distributions.\
                multivariate_normal.MultivariateNormal = self.model.likelihood(
                    self.model(test_x)
                )

        return observed_pred


class TorchGPRegressor(Regressor):

    def __init__(
            self,
            regressor=None,
            parameter=None,
            train_data: ExperimentData or List[ExperimentData] = None,
            design=None,
    ):
        """
        Adapter of the Regressor class for PyTorch models.

        Parameters
        ----------
        regressor : Any
            Any regressor model from mfb.machinelearning.gpr
        parameter : Any
            Any corresponding parameter data class
        train_data : f3dasm.design.ExperimentData
            ExperimentData object containing data to train the gp
        design : f3dasm.design.Domain
            Domain object corresponding to the training data
        """
        super().__init__(
            train_data=train_data,
            design=design,
        )
        self.regressor = regressor
        self.parameter = parameter

        self.train_x, self.train_y = self._data_to_x_y()

        self.surrogate = TorchGPSurrogate(
            model=self.regressor(
                train_x=self.train_x,
                train_y=self.train_y,
                likelihood=self.parameter.likelihood,
                covar_module=self.parameter.kernel,
                mean_module=self.parameter.mean,
            ),
            parameter=self.parameter
        )

    def _data_to_x_y(self):
        """
        Helper method to extract input and output compponents from train_data.

        Returns:
            train_x : torch.Tensor
                The input data used for training.
            train_y : torch.Tensor
                The output data used for training.
        """

        train_x = torch.tensor(
            self.train_data.get_input_data().values).to(torch.float32)
        train_y = torch.tensor(
            self.train_data.get_output_data().values).flatten().to(torch.float32)
        return train_x, train_y

    def train(
        self,
    ) -> Surrogate:
        """Trains the PyTorch Gaussian process.

        Returns:
            TorchGPSurrogate: Predictive surrogate model.
        """

        if self.parameter.noise_fix:
            # "Fixing" the possible noise values to a small number
            self.surrogate.model.likelihood = \
                gpytorch.likelihoods.GaussianLikelihood(
                    noise_constraint=gpytorch.constraints.Interval(
                        1e-6, 1.1e-6
                    )
                )

        # Get into training mode to find optimal model hyperparameters
        self.surrogate.model.train()
        self.surrogate.model.likelihood.train()

        # Use the adam optimizer
        optimizer = self.parameter.opt_algo(
            self.surrogate.model.parameters(
            ), **self.parameter.opt_algo_kwargs
        )

        # Loss for GPs - the marginal log likelihood
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(
            self.surrogate.model.likelihood, self.surrogate.model)

        best_loss = torch.inf
        best_params = None
        for i in range(self.parameter.training_iter):
            # Zero gradients from previous iteration
            optimizer.zero_grad()
            # Output from model
            output = self.surrogate.model.forward(self.train_x)
            # Calculate loss and backprop gradients
            if type(self.train_y) is list:
                self.train_y = torch.cat(self.train_y)
            loss = -mll(output, self.train_y)
            if loss < best_loss:
                best_params = self.surrogate.model.parameters()
                best_loss = loss
            loss.backward()
            if self.parameter.verbose_training:
                # Print training info
                print()
                print('Iter %d/%d' %
                      (i + 1, self.parameter.training_iter), end=' - ')
                print('loss', "%.3f" % loss.item())
            optimizer.step()

        self.surrogate.model.parameters = best_params

        return self.surrogate
