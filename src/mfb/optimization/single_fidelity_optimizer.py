"""Multi-fidelity function optimizer
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
import time
from typing import Any, Tuple
import logging
from f3dasm.datageneration.functions.function import Function
import gpytorch
import mfb
from mfb.machinelearning.acquisition_functions import UpperConfidenceBound
from mfb.machinelearning.gpr import Sogpr, Sogpr_Parameters
from mfb.optimization.acquisition_optimizer import Acquisition_Parameters, optimize_acquisition
from sklearn.preprocessing import StandardScaler

# Third-party
import numpy as np
import pandas as pd
import f3dasm
import torch

# Local
from ..utils import plot_iteration


#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'Martin van der Schelling']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


@dataclass
class BayesianOptimizationTorch_Parameters(
    f3dasm.optimization.optimizer.OptimizerParameters
):
    """Pre-initialized hyperparameters for the
    BayesianOptimizationTorch optimizer
    """

    regressor: Any = Sogpr
    acquisition: Any = UpperConfidenceBound
    regressor_hyperparameters: Sogpr_Parameters = Sogpr_Parameters()
    acquisition_hyperparameters: Acquisition_Parameters = \
        Acquisition_Parameters()
    n_init: int = 10
    visualize_iteration: bool = False
    save_progress: bool = True
    history_file_name: str = 'history_sf'
    # multinomial: bool = False
    hyperparameter_selection: str = "fixed"
    bma: bool = False


@dataclass
class BayesianOptimizationTorch(f3dasm.optimization.Optimizer):
    """Bayesian optimization implementation based on the gpytorch library.
    """

    # Data class attributes
    parameter: BayesianOptimizationTorch_Parameters = \
        BayesianOptimizationTorch_Parameters()

    def scale_output(self):
        """Method to scale the GP training output data
        and return the scaler object.
        """
        scaler = StandardScaler()
        self.data.data.data['output'] = scaler.fit_transform(
            self.data.data.data['output'].values)
        return scaler

    def inverse_scale_output(self):
        """Method to undo the scaling given a fitted scaler.
        """
        self.data.data.data['output'] = self.scaler.inverse_transform(
            self.data.data.data['output'].values
        )

    def save_progress(self, new_x, new_obj, function):
        """Method to update and save Bayesian optimization progress.

        Args:
            new_x (np.array): new design parameter found by optimizing the
                acquisition function.
            new_obj (np.array): new objective value found by evaluation the
                objective function at new_x.
        """
        # Unscale input
        lower, upper = function.scale_bounds.T
        history_input_unscaled = self.data.get_input_data().values * \
            (upper - lower) + lower
        new_x_unscaled = new_x * (upper - lower) + lower

        # Append the new values to existing DoE
        updated_history = np.vstack(
            (
                np.hstack((history_input_unscaled,
                          self.data.get_output_data())),
                np.hstack((new_x_unscaled, new_obj))
            )
        )

        # Create and save dataframe
        df_history = pd.DataFrame(
            columns=self.data.data.data.columns, data=updated_history
        )

        # try:
        #     history_file_name = self.parameter.history_file_name + \
        #         '_%d' % function.jobnumber
        # except:
        history_file_name = self.parameter.history_file_name

        df_history.to_csv(history_file_name + '.csv')

    def update_step(self, function: f3dasm.Function) -> Tuple:
        """Update step for Bayesian optimization.

        Args:
            function (Function): objective to evaluate the recommended
                design parameter at.

        Returns:
            Tuple: recommended design parameter and corresponding
                objective value.
        """

        # Specify design and corresponding dimensionality for regressor
        design = self.data.design
        self.dimensionality = len(design.input_space)

        # Update best output value found so far if applicable
        if self.parameter.acquisition_hyperparameters.best_f is not None:
            best_f_old = self.parameter.acquisition_hyperparameters.best_f

            if self.parameter.acquisition_hyperparameters.maximize:
                best_f_new = np.amax(self.data.data.data['output'].values)
                self.parameter.acquisition_hyperparameters.best_f = np.amax(
                    [best_f_old, best_f_new])
            else:
                best_f_new = np.amin(self.data.data.data['output'].values)
                self.parameter.acquisition_hyperparameters.best_f = np.amin(
                    [best_f_old, best_f_new])

        # Scale output training data
        self.scaler = self.scale_output()

        # Normalize best high-fidelity objective value
        self.parameter.acquisition_hyperparameters.best_f = float(self.scaler.transform(
            np.array(
                [[self.parameter.acquisition_hyperparameters.best_f]]
            )
        ))

        if self.parameter.bma:
            surrogate_list = []
            for kernel_class in [gpytorch.kernels.RBFKernel, gpytorch.kernels.MaternKernel, gpytorch.kernels.RQKernel]:

                self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
                    kernel_class()
                )

                # Build and train regressor
                regressor = self.parameter.regressor(
                    train_data=self.data,
                    design=self.data.design,
                    parameter=self.parameter.regressor_hyperparameters,
                )

                surrogate = regressor.train()

            surrogate_list.append(surrogate)
            model = None
        else:
            surrogate_list = None

            # Build and train regressor
            regressor = self.parameter.regressor(
                train_data=self.data,
                design=self.data.design,
                parameter=self.parameter.regressor_hyperparameters,
            )

            surrogate = regressor.train()
            model = surrogate.model

        # Reverse scale output training data
        self.inverse_scale_output()

        # Build acquisition function
        if self.parameter.acquisition.__name__ == 'MeanStdAcqCombination':
            self.parameter.acquisition_hyperparameters.base_acq = self.parameter.acquisition_hyperparameters.base_acq_class(
                surrogate_list=surrogate_list,
                model=model,
                **self.parameter.acquisition_hyperparameters.__dict__
            )

        acquisition = self.parameter.acquisition(
            surrogate_list=surrogate_list,
            model=model,
            **self.parameter.acquisition_hyperparameters.__dict__
        )

        # Unnormalize best high-fidelity objective value
        self.parameter.acquisition_hyperparameters.best_f = float(self.scaler.inverse_transform(
            np.array(
                [[self.parameter.acquisition_hyperparameters.best_f]]
            )
        ))

        # Determine new points to be added to GP training data
        new_x, _ = optimize_acquisition(
            acquisition, function, dimensionality=self.dimensionality)

        # logging.info("new_x (scaled) after optimize_acquisition %s" %
        #              str(new_x))

        # Unscale candidate design
        lower, upper = function.scale_bounds.T
        new_x_unscaled = new_x * (upper - lower) + lower
        # logging.info(
        #     "new_x_unscaled for objective evaluation %s" % str(new_x_unscaled)
        # )

        new_obj = function(new_x_unscaled)  # Expensive evaluation

        # while bool(new_obj == 0.):
        #     logging.error("No output found. Rerunning...")
        #     new_x = np.random.rand(*new_x.shape)

        #     # Unscale unit cube random design
        #     new_x = new_x * (upper - lower) + lower
        #     new_obj = function(new_x)

        try:
            function.iteration_number += 1
        except:
            pass

        if self.parameter.save_progress:
            self.save_progress(
                new_x=new_x,
                new_obj=new_obj, function=function
            )

        # # Scale input recommendation to unit cube
        # new_x = (new_x - lower) / (upper - lower)
        # logging.info(
        #     "new_x after scaling down to unit cube for training data %s" % str(new_x))

        return new_x, new_obj, surrogate, acquisition, self.scaler

    def iterate(self, iterations: int, function: Function, jobnumber: int):
        """Calls the update_step function multiple times.

        Parameters
        ----------
        iterations
            number of iterations
        function
            objective function to evaluate
        """

        self._initialize_selection()

        start = time.time()
        for i in range(iterations):

            print()
            logging.info("job %d iteration %d / %d" %
                         (jobnumber, i + 1, iterations))

            self._update_selection()

            # Perform the update step
            x, y, surrogate, acquisition, scaler = self.update_step(
                function=function
            )

            # Visualization
            if self.parameter.visualize_iteration:
                if hasattr(function, 'base_fun'):
                    function_plot = function.base_fun
                else:
                    function_plot = function
                plot_iteration(function=function_plot, train_data=self.data, surrogate=surrogate, acquisition=acquisition,
                               scaler=scaler, iteration=i,)

            # Set values based on maximization or minimization problem
            if self.parameter.acquisition_hyperparameters.maximize:
                flip = 1
                opt_val = self.data.get_output_data().values.max()
            else:
                flip = -1
                opt_val = self.data.get_output_data().values.min()

            # Perform actions based on new optimum found
            if bool(flip * float(y) > flip * opt_val):
                logging.info('job %d: new optimum found.' % jobnumber)

                self.parameter.acquisition_hyperparameters.stagnation = 0
                self.parameter.acquisition_hyperparameters.penalty = self._calculate_penalty()

                self._improvement_selection()

            else:
                self.parameter.acquisition_hyperparameters.stagnation += 1

            try:
                function.iteration_number = i + 1
            except:
                pass

            self.add_iteration_to_data(x, y)

            if self.parameter.hyperparameter_selection == 'scheduling':
                self.parameter.scheduling_iteration += 1

        end = time.time()

        logging.info('job %d optimization time = %.3f' %
                     (jobnumber, (end - start)))

    def _calculate_penalty(self):
        min_data = self.data.get_output_data().min().values
        mean_data = self.data.get_output_data().mean().values
        std_data = self.data.get_output_data().std().values
        stagnation_penalty = self.parameter.acquisition_hyperparameters.beta * \
            (mean_data - min_data) / std_data

        return stagnation_penalty

    def _initialize_selection(self):
        if self.parameter.hyperparameter_selection == 'multinomial':
            self.parameter.kernel_weights = np.array([1] * 3)
            self.parameter.acq_weights = np.array([1] * 3)
        elif self.parameter.hyperparameter_selection == 'random':
            ...
        elif self.parameter.hyperparameter_selection == 'scheduling':
            self.parameter.scheduling_dict = {
                'exploitation': 1,
                'exploration': 1,
            }

            self.parameter.MeanStd_weights = self.parameter.scheduling_dict['exploitation'] * \
                [(1, 0)] + self.parameter.scheduling_dict['exploration'] * [(0, 1)]

            self.parameter.scheduling_period = len(
                self.parameter.MeanStd_weights)  # = 2
            self.parameter.scheduling_iteration = 0
            self.parameter.scheduling_strategy = []
            self.parameter.scheduling_strategy_list = []
        elif self.parameter.hyperparameter_selection == 'combination':
            self.parameter.stagnation = 0
            self.parameter.stagnation_penalty = self._calculate_penalty()
        elif self.parameter.hyperparameter_selection == 'armed_bandits':
            ...

    def _update_selection(
            self,
    ):
        kernels = [
            gpytorch.kernels.RBFKernel,
            gpytorch.kernels.MaternKernel,
            gpytorch.kernels.RQKernel,
        ]

        acqs = [
            mfb.machinelearning.acquisition_functions.ExpectedImprovement,
            mfb.machinelearning.acquisition_functions.ProbabilityOfImprovement,
            mfb.machinelearning.acquisition_functions.UpperConfidenceBound,
        ]

        if self.parameter.hyperparameter_selection == "multinomial":
            acq_probs = self.parameter.acq_weights / \
                np.sum(self.parameter.acq_weights)
            self.parameter.acq_index = np.random.multinomial(
                1, acq_probs).argmax()
            acq_choice = acqs[self.parameter.acq_index]

            kernel_probs = self.parameter.kernel_weights / \
                np.sum(self.parameter.kernel_weights)
            self.parameter.kernel_index = np.random.multinomial(
                1, kernel_probs).argmax()
            kernel_choice = kernels[self.parameter.kernel_index]

        if self.parameter.hyperparameter_selection == "random":
            acq_choice = np.random.choice(acqs)
            kernel_choice = np.random.choice(kernels)

        if self.parameter.hyperparameter_selection in ["multinomial", "random"]:
            self.parameter.acquisition = acq_choice
            if acq_choice.__name__ == 'UpperConfidenceBound':
                self.parameter.acquisition_hyperparameters.beta = 2.
            # self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
            #     kernel_choice()
            # )

        if self.parameter.hyperparameter_selection == 'scheduling':
            if self.parameter.scheduling_iteration == self.parameter.scheduling_period:
                self.parameter.scheduling_strategy_list.append(
                    self.parameter.scheduling_strategy)

                # print(self.parameter.scheduling_strategy)
                # print(self.parameter.scheduling_strategy_list)
                exploitation_balance = self.parameter.scheduling_strategy.count(
                    'exploitation') - self.parameter.scheduling_dict['exploitation']
                exploration_balance = self.parameter.scheduling_strategy.count(
                    'exploration') - self.parameter.scheduling_dict['exploration']

                if exploitation_balance == 0:
                    self.parameter.scheduling_dict['exploitation'] += 2
                else:
                    self.parameter.scheduling_dict['exploitation'] = max(
                        1, self.parameter.scheduling_dict['exploitation'] - 1)

                if exploration_balance == 0:
                    self.parameter.scheduling_dict['exploitation'] += 1
                    self.parameter.scheduling_dict['exploration'] += 1
                else:
                    self.parameter.scheduling_dict['exploration'] = max(
                        1, self.parameter.scheduling_dict['exploration'] - 1)

                self.parameter.MeanStd_weights = self.parameter.scheduling_dict['exploitation'] * \
                    [(1, 0)] + self.parameter.scheduling_dict['exploration'] * [(0, 1)]
                self.parameter.scheduling_period = len(
                    self.parameter.MeanStd_weights)
                self.parameter.scheduling_iteration = 0
                self.parameter.scheduling_strategy = []
            else:
                self.parameter.acquisition = mfb.machinelearning.acquisition_functions.MeanStdCombination
                mean_weight, std_weight = self.parameter.MeanStd_weights[
                    self.parameter.scheduling_iteration]
                # if mean_weight == 1:
                #     print('mean')
                # else:
                #     print('std')
                self.parameter.acquisition_hyperparameters.mean_weight = mean_weight
                self.parameter.acquisition_hyperparameters.std_weight = std_weight

    def _improvement_selection(self):
        if self.parameter.hyperparameter_selection == 'scheduling':
            if self.parameter.scheduling_iteration < self.parameter.scheduling_dict['exploitation']:
                self.parameter.scheduling_strategy.append('exploitation')
            else:
                self.parameter.scheduling_strategy.append('exploration')

        if self.parameter.hyperparameter_selection == "multinomial":
            self.parameter.acq_weights[self.parameter.acq_index] += 1
            self.parameter.kernel_weights[self.parameter.kernel_index] += 1
