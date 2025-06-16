"""Adapter classes for PyTorch-based regressors and surogates
"""

#                                                                       Modules
# =============================================================================

# Standard
import copy
from dataclasses import dataclass
import logging
from typing import Any, List

# Third-party
import gpytorch
from matplotlib import cm, colors, pyplot as plt
from mfb.utils import rgetattr, rsetattr
import numpy as np
import pandas as pd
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

        model = self.regressor(
            train_x=self.train_x,
            train_y=self.train_y,
            likelihood=self.parameter.likelihood,
            covar_module=self.parameter.kernel,
            mean_module=self.parameter.mean,
        )

        self.surrogate = TorchGPSurrogate(
            model=model,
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
        fix_name_value_list: list = [],
        state_dict: Any = None,
        mll_restarts: int = 1,
        jobnumber=0,
        outer_iteration=0,
        outer_iterations=0,
    ) -> Surrogate:
        """Trains the PyTorch Gaussian process.

        Returns:
            TorchGPSurrogate: Predictive surrogate model.
        """
        model = self.surrogate.model

        # Make model parameter fixtures
        for name, _, _ in model.named_parameters_and_constraints():
            for fix_name, fix_value in fix_name_value_list:
                if fix_name == 'noise':
                    fix_name = 'likelihood.noise_covar.raw_noise'
                if self.__class__.__name__ == 'Cokgj':
                    if fix_name == 'rho':
                        fix_name = 'raw_rho'
                    if fix_name == 'outputscale_hf':
                        fix_name = 'covar_module_list.1.raw_outputscale'
                    if fix_name == 'lengthscale_hf':
                        fix_name = 'covar_module_list.1.base_kernel.raw_lengthscale'
                    if fix_name == 'outputscale_lf':
                        fix_name = 'covar_module_list.0.raw_outputscale'
                    if fix_name == 'lengthscale_lf':
                        fix_name = 'covar_module_list.0.base_kernel.raw_lengthscale'
                else:
                    if fix_name in ['outputscale_hf', 'raw_outputscale']:
                        fix_name = 'covar_module.raw_outputscale'
                    if fix_name in ['lengthscale_hf', 'raw_lengthscale']:
                        fix_name = 'covar_module.base_kernel.raw_lengthscale'
                    if self.__class__.__name__ == 'MultitaskGPR':
                        if fix_name == 'covar_factor':
                            fix_name = 'task_covar_module.raw_covar_factor'
                if fix_name in name:
                    if '.' in name:
                        param_parent_module = rgetattr(
                            model, '.'.join(name.split('.')[:-1])
                        )
                        param_child_name = name.split('.')[-1]
                    else:
                        param_parent_module = model
                        param_child_name = name

                    param_parent_module.register_constraint(
                        param_child_name,
                        gpytorch.constraints.Interval(
                            # fix_value, fix_value + 1e-6
                            fix_value * 0.999, fix_value * 1.001
                        )
                    )

        best_loss = torch.inf
        new_state_dict = copy.deepcopy(model.state_dict())

        for i_restart in range(mll_restarts):
            # print('Likelihood opt. attempt %d' % (i_restart + 1))
            if state_dict is not None and i_restart == 0:
                model.load_state_dict(state_dict)
            else:
                model.likelihood.raw_noise = torch.nn.init.normal_(
                    torch.zeros(1)
                )

                if hasattr(model, 'raw_noise_lf'):
                    model.raw_noise_lf = torch.nn.Parameter(
                        torch.nn.init.normal_(
                            torch.zeros(1)
                        )
                    )

                if hasattr(model, 'raw_noise_hf'):
                    model.raw_noise_hf = torch.nn.Parameter(
                        torch.nn.init.normal_(
                            torch.zeros(1)
                        )
                    )

                if hasattr(model, 'task_covar_module'):
                    model.task_covar_module.raw_covar_factor = torch.nn.Parameter(
                        torch.nn.init.normal_(
                            torch.zeros(2, 1)
                        )
                    )
                    model.task_covar_module.raw_var = torch.nn.Parameter(
                        torch.nn.init.normal_(
                            torch.zeros(2)
                        )
                    )

                if hasattr(model, 'covar_module'):
                    model.covar_module.base_kernel.raw_lengthscale = torch.nn.Parameter(
                        torch.nn.init.normal_(
                            torch.zeros(1, 1)
                        )
                    )
                    model.covar_module.raw_outputscale = torch.nn.Parameter(
                        torch.nn.init.normal_(
                            torch.tensor(0.)
                        )
                    )
                    # if hasattr(model.covar_module.base_kernel, 'raw_alpha'):
                    #     model.covar_module.base_kernel.raw_alpha = torch.nn.Parameter(
                    #         torch.nn.init.normal_(
                    #             torch.zeros(1)
                    #         )
                    #     )
                else:
                    for k in range(2):
                        model.covar_module_list[k].base_kernel.raw_lengthscale = torch.nn.Parameter(
                            torch.nn.init.normal_(
                                torch.zeros(1, 1)
                            )
                        )
                        model.covar_module_list[k].raw_outputscale = torch.nn.Parameter(
                            torch.nn.init.normal_(
                                torch.tensor(0.)
                            )
                        )
                        # if hasattr(model.covar_module_list[k].base_kernel, 'raw_alpha'):
                        #     model.covar_module_list[k].base_kernel.raw_alpha = torch.nn.Parameter(
                        #         torch.nn.init.normal_(
                        #             torch.zeros(1)
                        #         )
                        #     )

            # model.likelihood.noise_covar.raw_noise_constraint = gpytorch.constraints.GreaterThan(
            #     1e-4)

            # Get into training mode to find optimal model hyperparameters
            model.train()
            model.likelihood.train()

            # Construct optimizer
            optimizer = self.parameter.opt_algo(
                model.parameters(
                ), **self.parameter.opt_algo_kwargs
            )

            # Loss for GPs - the marginal log likelihood
            mll = gpytorch.mlls.ExactMarginalLogLikelihood(
                model.likelihood, model)

            params_loss_list = []
            raw_params_loss_list = []
            for i in range(self.parameter.training_iter):
                # Zero gradients from previous iteration
                optimizer.zero_grad()
                # Output from model
                output = model.forward(self.train_x)
                # Calculate loss and backprop gradients
                if type(self.train_y) is list:
                    train_y = torch.cat(self.train_y)
                else:
                    train_y = self.train_y.clone()

                current_state_dict = copy.deepcopy(model.state_dict())
                for key, value in current_state_dict.items():
                    # if key == 'task_covar_module.raw_var' and i % 20 == 0:
                    #     value *= torch.nan
                    if value.isnan().any().item():
                        # current_state_dict[key] = torch.nn.init.normal_(
                        # new_value = torch.nn.init.normal_(
                        #     current_state_dict[key])
                        logging.error(
                            'job %d iteration %d / %d LL opt. attempt %d iteration %d / %d: %s contains a NaN value. Abandoning training attempt.' % (jobnumber, outer_iteration + 1, outer_iterations, i_restart + 1, i + 1, self.parameter.training_iter, key))
                        # rsetattr(model, key, torch.nn.Parameter(new_value))
                        break
                # model.load_state_dict(current_state_dict)

                if value.isnan().any().item():
                    break

                try:
                    loss = -mll(output, train_y)
                    loss.backward()
                except:
                    logging.error(
                        "job %d iteration %d / %d LL opt. attempt %d iteration %d / %d: LL could not be calculated, likely due to covariance matrix that is not p.d. Abandoning training attempt." % (jobnumber, outer_iteration + 1, outer_iterations, i_restart + 1, i + 1, self.parameter.training_iter))
                    break

                if self.parameter.verbose_training:
                    raw_params_loss = [p.item() for (
                        _, p, _) in model.named_parameters_and_constraints()] + [loss.item()]
                    # params_loss = [c.transform(p).item() for (
                    #     _, p, c) in model.named_parameters_and_constraints()] + [loss.item()]
                    raw_params_loss_list.append(raw_params_loss)
                    # params_loss_list.append(params_loss)

                if loss < best_loss:
                    # print('Att. %d, %d / %d: %f' %
                    #       (i_restart + 1, i + 1, self.parameter.training_iter, loss.item()))
                    best_loss = loss
                    new_state_dict = copy.deepcopy(model.state_dict())
                    # print(new_state_dict)

                    if self.parameter.verbose_training:
                        pass
                        # params_loss = [c.transform(p).item() for (
                        #     _, p, c) in model.named_parameters_and_constraints()] + [-loss.item()]
                        # params_loss_list.append(params_loss)
                        # logging.info(params_loss)
                        logging.info(
                            "job %d iteration %d / %d LL opt. attempt %d iteration %d / %d: LL = %f" %
                            (jobnumber, outer_iteration + 1, outer_iterations, i_restart + 1, i + 1, self.parameter.training_iter, -loss.item()))

                    # # Print training info
                    # print()
                    # print('Optimizing likelhood: iteration %d/%d' %
                    #       (i + 1, self.parameter.training_iter))
                    # print('noise (total)        = %f' %
                    #       model.likelihood.noise.item())
                    # if hasattr(model, 'noise'):
                    #     for k in range(2):
                    #         print('noise (fid %d)        = %f' %
                    #               (k, model.noise[k].item()))
                    # if hasattr(model, 'rho'):
                    #     print('rho                  = %f' % model.rho.item())
                    # if hasattr(model, 'task_covar_module'):
                    #     print('covariance factor    = %s' %
                    #           model.task_covar_module.covar_factor.tolist())
                    #     print('inner variance       = %s' %
                    #           model.task_covar_module.var.tolist())
                    # if hasattr(model, 'covar_module'):
                    #     print('length scale         = %f' %
                    #           model.covar_module.base_kernel.lengthscale.item())
                    #     print('output scale         = %f' %
                    #           model.covar_module.outputscale.item())
                    # else:
                    #     for k in range(2):
                    #         print('length scale (fid %d) = %f' % (k,
                    #                                               model.covar_module_list[k].base_kernel.lengthscale.item()))
                    #         print('output scale (fid %d) = %f' % (k,
                    #                                               model.covar_module_list[k].outputscale.item()))
                    # print("loss                 = %.3f" % loss.item())
                optimizer.step()

            if self.parameter.verbose_training:
                params_history = np.array(raw_params_loss_list)[:, :-1]
                loss_history = np.array(raw_params_loss_list)[:, -1]
                columns = ['.'.join([s[0] for s in n.replace('raw_', '').split('.')])
                           for (n, _) in model.named_parameters()]
                fig, (ax_param, ax_loss) = plt.subplots(ncols=1, nrows=2)
                im = ax_param.imshow(
                    params_history.T,
                    aspect='auto',
                    cmap=cm.coolwarm,
                    norm=colors.CenteredNorm()
                    # aspect=self.parameter.training_iter // (
                    #     2 * params_history.shape[1])
                )
                ax_param.set_yticks(range(params_history.shape[1]))
                ax_param.set_yticklabels(columns)
                ax_param.set_title('Iter. %d / %d att. %d' %
                                   (outer_iteration + 1, outer_iterations, i_restart + 1))

                ax_loss.plot(loss_history)
                ax_loss.set_xlabel('training iteration')
                ax_loss.set_ylabel('NLL')

                fig.colorbar(im)
                fig.tight_layout()
                # columns = [n.replace('raw_', '') for (
                #     n, _) in model.named_parameters()] + ['NLL']
                # df = pd.DataFrame(data=data, columns=columns)
                # logging.info(df)

            # Return to evaluation mode
            model.eval()
            model.likelihood.eval()

        model.load_state_dict(new_state_dict)

        return self.surrogate
