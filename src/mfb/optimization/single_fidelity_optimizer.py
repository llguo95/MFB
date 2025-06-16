"""Single-fidelity function optimizer
"""

#                                                                       Modules
# =============================================================================

# Standard
import copy
from dataclasses import dataclass
import os
import time
from typing import Any, Tuple
import logging
from f3dasm.datageneration.functions.function import Function
import gpytorch

from matplotlib import pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance_matrix

# Third-party
import numpy as np
import pandas as pd
import f3dasm
import torch

# Local
from ..utils import gp_metrics, plot_iteration, plot_ada_input
from ..machinelearning.acquisition_functions import ExpectedImprovement, MeanStdCombination, ProbabilityOfImprovement, UpperConfidenceBound
from ..machinelearning.dataset_to_model import dataset_to_informed_surrogate
from ..machinelearning.gpr import Sogpr, Sogpr_Parameters
from ..optimization.acquisition_optimizer import Acquisition_Parameters, optimize_acquisition
from mfb import utils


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
    acq_opt_iterations: int = 100
    visualize_iteration: bool = False
    save_progress: bool = True
    hyperparameter_selection: str = "fixed"
    bma: bool = False
    save_r2: bool = True
    gp_initialization: bool = False
    input_distance_threshold: float = 'no_threshold'
    input_distance_threshold_end: float = 'fixed_threshold'
    iterations: int = None
    r2_threshold: float = 0.75
    n_check_factor: float = 1.5
    plot_mll: bool = False
    verbose_outer_loop: bool = False
    verbose_gpi: bool = False


@dataclass
class BayesianOptimizationTorch(f3dasm.optimization.Optimizer):
    """Bayesian optimization implementation based on the gpytorch library.
    """

    # Data class attributes
    parameter: BayesianOptimizationTorch_Parameters = \
        BayesianOptimizationTorch_Parameters()

    def scale_input(self, bounds):
        """Method to scale the GP training input data by fidelity by the given bounds.
        """
        lower, upper = bounds.T
        self.train_data.data.data['input'] = (
            self.train_data.get_input_data() - lower) / (upper - lower)
        self.test_data.data.data['input'] = (
            self.test_data.get_input_data() - lower) / (upper - lower)

    def inverse_scale_input(self, bounds):
        """Method to scale the GP training input data by fidelity by the given bounds.
        """
        lower, upper = bounds.T
        self.train_data.data.data['input'] = self.train_data.get_input_data(
        ) * (upper - lower) + lower
        self.test_data.data.data['input'] = self.test_data.get_input_data(
        ) * (upper - lower) + lower

    def scale_output(self):
        """Method to scale the GP training output data
        and return the scaler object.
        """
        scaler = StandardScaler()
        self.train_data.data.data['output'] = scaler.fit_transform(
            self.train_data.data.data['output'].values)
        self.test_data.data.data['output'] = scaler.transform(
            self.test_data.data.data['output'].values)
        return scaler

    def inverse_scale_output(self):
        """Method to undo the scaling given a fitted scaler.
        """
        self.train_data.data.data['output'] = self.scaler.inverse_transform(
            self.train_data.data.data['output'].values
        )
        self.test_data.data.data['output'] = self.scaler.inverse_transform(
            self.test_data.data.data['output'].values
        )

    def save_progress(self, jobnumber, new_x=None, new_obj=None):
        """Method to update and save Bayesian optimization progress.

        Args:
            new_x (np.array): new design parameter found by optimizing the
                acquisition function.
            new_obj (np.array): new objective value found by evaluation the
                objective function at new_x.
        """

        path = 'optimization_histories/optimization_history_%d' % jobnumber

        if not os.path.exists('optimization_histories'):
            os.mkdir('optimization_histories')
        if not os.path.exists(path + '.csv'):
            # Record entire (initial) history
            history_input = self.data.get_input_data().values

            if new_x is not None and new_obj is not None:
                # Append the new values to existing DoE
                updated_history = np.vstack(
                    (
                        np.hstack((history_input,
                                   self.data.get_output_data())),
                        np.hstack((new_x, new_obj))
                    )
                )
            else:
                updated_history = np.hstack(
                    (history_input, self.data.get_output_data()))

            df = pd.DataFrame(
                columns=self.data.data.data.columns, data=updated_history
            )
        else:
            df = pd.read_csv(path + '.csv', header=[0, 1], index_col=0)
            # df.loc[len(df.index)] = np.hstack(
            #     (new_x, new_obj)
            # ).flatten()

            new_row = np.hstack(
                (new_x, new_obj)
            ).flatten()

            df = pd.concat(
                [df, pd.DataFrame([new_row], columns=df.columns)], ignore_index=True)

        df.to_csv(path + '.csv')

        return path

    def save_hyperparameter_progress(self, acquisition_name, jobnumber, threshold=None, threshold_met=None,):
        if not os.path.exists('acquisition_histories'):
            os.mkdir('acquisition_histories')
        if not os.path.exists('acquisition_histories/acquisition_history_%d.csv' % jobnumber):
            if threshold is None:
                df = pd.DataFrame(
                    columns=['Acquisition'], data=[acquisition_name]
                )
            else:
                df = pd.DataFrame(
                    columns=['Acquisition', 'Threshold', 'Threshold met'], data=[(acquisition_name, threshold, threshold_met)]
                )
        else:
            df = pd.read_csv(
                'acquisition_histories/acquisition_history_%d.csv' % jobnumber, index_col=0)
            if threshold is None:
                df.loc[len(df.index)] = [acquisition_name]
            else:
                df.loc[len(df.index)] = [
                    acquisition_name, threshold, threshold_met]
        df.to_csv(
            'acquisition_histories/acquisition_history_%d.csv' % jobnumber)

    def save_r2_progress(self, r2, mse, TLL, jobnumber):
        if not os.path.exists('r2_histories'):
            os.mkdir('r2_histories')
        if not os.path.exists('r2_histories/r2_history_%d.csv' % jobnumber):
            df = pd.DataFrame(
                columns=['r2', 'mse', 'TLL'], data=[(r2, mse, TLL)]
            )
        else:
            df = pd.read_csv(
                'r2_histories/r2_history_%d.csv' % jobnumber, index_col=0)
            df.loc[len(df.index)] = np.hstack((r2, mse, TLL))
        df.to_csv(
            'r2_histories/r2_history_%d.csv' % jobnumber)

    def _select_new_candidate(self, function, surrogate, jobnumber, iteration, samples_bounds):
        if self.parameter.input_distance_threshold == 'no_threshold' or self.parameter.hyperparameter_selection == 'fixed':
            acquisition = self.parameter.acquisition(
                model=surrogate.model,
                **self.parameter.acquisition_hyperparameters.__dict__
            )

            # Determine new points to be added to GP training data
            new_x, _ = optimize_acquisition(
                acq_f=acquisition,
                function=function,
                dimensionality=self.dimensionality,
                optimizer_type=self.parameter.acquisition_hyperparameters.optimizer_type,
                acq_restarts=self.parameter.acquisition_hyperparameters.acq_restarts,
                acq_opt_iterations=self.parameter.acq_opt_iterations,
                verbose_acquisition=self.parameter.acquisition_hyperparameters.verbose_acquisition,
                outer_iteration=iteration,
                outer_iterations=self.parameter.iterations,
            )

            if self.parameter.hyperparameter_selection != 'fixed':
                self.save_hyperparameter_progress(
                    acquisition_name=self.parameter.acquisition.__name__,
                    jobnumber=jobnumber,
                )

        else:
            if self.parameter.input_distance_threshold != 'no_threshold':
                self.parameter.input_distance_threshold = float(
                    self.parameter.input_distance_threshold
                )

            exploitation_scores = []
            new_x_candidates = []
            acquisition_classes = [
                ExpectedImprovement,
                UpperConfidenceBound,
                ProbabilityOfImprovement,
            ]

            # Loop over all belief model types to obtain design parameter candidates
            for acquisition_class in acquisition_classes:
                if acquisition_class.__name__ == "UpperConfidenceBound":
                    self.parameter.acquisition_hyperparameters.beta = (
                        self.parameter.acquisition_hyperparameters.maximize * 2 - 1) * 2.
                else:
                    self.parameter.acquisition_hyperparameters.beta = 0.
                acquisition = acquisition_class(
                    model=surrogate.model,
                    **self.parameter.acquisition_hyperparameters.__dict__
                )

                # Determine new points to be added to GP training data
                new_x, _ = optimize_acquisition(
                    acq_f=acquisition,
                    function=function,
                    dimensionality=self.dimensionality,
                    optimizer_type=self.parameter.acquisition_hyperparameters.optimizer_type,
                    acq_restarts=self.parameter.acquisition_hyperparameters.acq_restarts,
                    acq_opt_iterations=self.parameter.acq_opt_iterations,
                )
                new_x_candidates.append(new_x)

                if self.parameter.verbose_outer_loop:
                    utils.plot_gpr_acquisition(
                        dimensionality=self.dimensionality,
                        scaler=self.scaler,
                        train_data=self.train_data,
                        parameter=self.parameter,
                        function=None,
                        iteration=iteration,
                        samples_bounds=samples_bounds,
                        surrogate=None,
                        new_x=new_x,
                        new_obj=None,
                        acquisition=acquisition,
                        plot_outer=False,
                    )

                input_values = self.train_data.get_input_data().values

                # Calculate input-based minimum distances score
                input_values_new = np.vstack((input_values.copy(), new_x))
                dist_mat_new = distance_matrix(
                    input_values_new, input_values_new)

                dist_min_list = []
                for dist_row in dist_mat_new[:-1, :-1]:
                    dist_row_min = dist_row[dist_row > 0.].min()
                    dist_min_list.append(dist_row_min)

                dist_median = np.median(dist_min_list)
                new_min = dist_mat_new[-1][dist_mat_new[-1] > 0.].min()

                # Calculate exploitation score in (-inf, +inf)
                exploitation_score = np.log10(dist_median / new_min)

                exploitation_scores.append(exploitation_score)

            if self.parameter.input_distance_threshold_end in ['fixed_threshold', 'adaptive_threshold']:
                threshold = self.parameter.input_distance_threshold
            else:
                self.parameter.input_distance_threshold_end = float(
                    self.parameter.input_distance_threshold_end
                )
                threshold = iteration / self.parameter.iterations * \
                    self.parameter.input_distance_threshold_end + \
                    (1 - iteration / self.parameter.iterations) * \
                    self.parameter.input_distance_threshold

            # if self.dimensionality == 2 and self.parameter.visualize_iteration:
            #     plot_ada_input(
            #         x=input_values[:, 0],
            #         y=input_values[:, 1],
            #         threshold=threshold,
            #         dist_median=dist_median,
            #         new_x_candidates=new_x_candidates
            #     )

            # Accept acquisition candidates based on exploitation scores and threshold
            accepted_indices_bool = np.array(
                exploitation_scores) < threshold
            accepted_indices = np.arange(len(accepted_indices_bool))[
                accepted_indices_bool]

            if len(accepted_indices) != 0:
                # Select candidate randomly from accepted candidates
                if self.parameter.hyperparameter_selection == 'multinomial':
                    accepted_probs = accepted_indices_bool * self.parameter.acq_probs / \
                        np.sum(accepted_indices_bool *
                               self.parameter.acq_probs)
                    new_x_index = np.random.multinomial(
                        1, accepted_probs).argmax()
                elif self.parameter.hyperparameter_selection == 'random':
                    new_x_index = np.random.choice(accepted_indices)
                self.save_hyperparameter_progress(
                    acquisition_name=acquisition_classes[new_x_index].__name__,
                    jobnumber=jobnumber,
                    threshold=threshold,
                    threshold_met=True,
                )
                new_x = new_x_candidates[new_x_index]

                if self.parameter.input_distance_threshold_end == 'adaptive_threshold':
                    threshold -= .05
            else:
                # Select candidate randomly if there are no acceptable candidates, and make note
                logging.info(
                    "job %d iteration %d / %d: No acceptable candidate with threshold %f. Selecting randomly." % (
                        jobnumber, iteration +
                        1, self.parameter.iterations, self.parameter.input_distance_threshold
                    )
                )

                if self.parameter.hyperparameter_selection == 'multinomial':
                    new_x_index = np.random.multinomial(
                        1, self.parameter.acq_probs).argmax()
                elif self.parameter.hyperparameter_selection == 'random':
                    new_x_index = np.random.choice(
                        range(len(acquisition_classes))
                    )
                self.save_hyperparameter_progress(
                    acquisition_name=acquisition_classes[new_x_index].__name__,
                    jobnumber=jobnumber,
                    threshold=threshold,
                    threshold_met=False,
                )
                new_x = new_x_candidates[new_x_index]

                if self.parameter.input_distance_threshold_end == 'adaptive_threshold':
                    threshold += .05

            if self.parameter.input_distance_threshold_end in ['fixed_threshold', 'adaptive_threshold']:
                self.parameter.input_distance_threshold = threshold

        return new_x, acquisition

    def _test_train_split(self, n_splits=5):
        input_data_values = self.data.get_input_data().values
        output_data_values = self.data.get_output_data().values

        n_test = max(2, len(input_data_values) // n_splits)
        train_input_data_values = input_data_values[n_test:]
        train_output_data_values = output_data_values[n_test:]
        train_data = f3dasm.ExperimentData(design=self.data.design)
        train_data.add_numpy_arrays(
            input=train_input_data_values, output=train_output_data_values)

        test_input_data_values = input_data_values[:n_test]
        test_output_data_values = output_data_values[:n_test]
        test_data = f3dasm.ExperimentData(design=self.data.design)
        test_data.add_numpy_arrays(
            input=test_input_data_values, output=test_output_data_values)

        self.train_data = train_data
        self.test_data = test_data

    def update_step(self, function: f3dasm.Function, jobnumber: int = None, iteration: int = None,
                    samples_bounds=None,) -> Tuple:
        """Update step for Bayesian optimization.

        Args:
            function (Function): objective to evaluate the recommended
                design parameter at.

        Returns:
            Tuple: recommended design parameter and corresponding
                objective value.
        """

        # Specify dimensionality for acquisition
        self.dimensionality = len(self.train_data.design.input_space)

        # Update best output value found so far if applicable
        best_f_old = self.parameter.acquisition_hyperparameters.best_f

        if self.parameter.acquisition_hyperparameters.maximize:
            best_f_new = np.amax(self.train_data.data.data['output'].values)
            self.parameter.acquisition_hyperparameters.best_f = np.amax(
                [best_f_old, best_f_new])
        else:
            best_f_new = np.amin(self.train_data.data.data['output'].values)
            self.parameter.acquisition_hyperparameters.best_f = np.amin(
                [best_f_old, best_f_new])

        # Normalize input training data
        self.scale_input(bounds=function.scale_bounds)
        # Standardize output training data
        self.scaler = self.scale_output()
        # Standardize best objective value
        self.parameter.acquisition_hyperparameters.best_f = float(self.scaler.transform(
            np.array(
                [[self.parameter.acquisition_hyperparameters.best_f]]
            )
        ))

        regression_covar_base_name = None
        fix_name_value_list = []
        state_dict = None

        # Initialize Gaussian process
        if self.parameter.gp_initialization:
            if len(self.train_data) == self.n_check:
                logging.info('job %d initializing GP (total of %d training data points).' % (
                    jobnumber, self.n_check))
                self.n_check = max(
                    self.n_check + 1,
                    int(self.n_check * self.parameter.n_check_factor)
                )
                self.state_dict_path, state_dict = dataset_to_informed_surrogate(
                    regression_input_data=self.train_data.get_input_data().values,
                    regression_output_data=self.train_data.get_output_data().values,
                    regression_type='Sogpr',
                    path=self.path,
                    data_bounds=samples_bounds,
                    mll_restarts=self.parameter.regressor_hyperparameters.mll_restarts,
                    n_splits=min(5, len(self.train_data) // 2),
                    jobnumber=jobnumber,
                    test_input_data=self.test_data.get_input_data().values,
                    test_output_data=self.test_data.get_output_data().values,
                    r2_threshold=self.parameter.r2_threshold,
                    optimization_verbose_outer_loop=self.parameter.verbose_outer_loop,
                    scaler=self.scaler,
                    optimization_parameters=self.parameter,
                    verbose=self.parameter.verbose_gpi,
                )
            else:
                state_dict = torch.load(self.state_dict_path)
            regression_covar_base_name = state_dict.pop(
                'regression_covar_base_name'
            )
            fix_name_value_list = state_dict.pop(
                'fix_name_value_list'
            )

        # Override kernel type
        if regression_covar_base_name is not None:
            regression_covar_base_class = getattr(
                gpytorch.kernels, regression_covar_base_name
            )
            self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
                regression_covar_base_class(
                    ard_num_dims=1)
            )

        mll_restarts = self.parameter.regressor_hyperparameters.mll_restarts

        if self.parameter.bma:
            surrogate_list = []
            for kernel_class in [gpytorch.kernels.RBFKernel, gpytorch.kernels.MaternKernel, gpytorch.kernels.RQKernel]:

                self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
                    kernel_class()
                )

                # Build and train regressor
                regressor = self.parameter.regressor(
                    train_data=self.train_data,
                    design=self.train_data.design,
                    parameter=self.parameter.regressor_hyperparameters,
                )

                surrogate = regressor.train(
                    fix_name_value_list=fix_name_value_list,
                    state_dict=state_dict,
                    mll_restarts=mll_restarts,
                    jobnumber=jobnumber,
                    outer_iteration=iteration,
                    outer_iterations=self.parameter.iterations,
                )

            surrogate_list.append(surrogate)
            model = None
        else:
            surrogate_list = None

            try:
                # Build and train regressor
                regressor = self.parameter.regressor(
                    train_data=self.train_data,
                    design=self.train_data.design,
                    parameter=self.parameter.regressor_hyperparameters,
                )

                surrogate = regressor.train(
                    fix_name_value_list=fix_name_value_list,
                    state_dict=state_dict,
                    mll_restarts=mll_restarts,
                    jobnumber=jobnumber,
                    outer_iteration=iteration,
                    outer_iterations=self.parameter.iterations,
                )
            except:
                # Build and train (standard) regressor
                logging.info(
                    "job %d bad state dictionary found. Reverting to standard regressor model parameters." % jobnumber
                )
                regressor = self.parameter.regressor(
                    train_data=self.train_data,
                    design=self.train_data.design,
                )

                surrogate = regressor.train(
                    jobnumber=jobnumber,
                    outer_iteration=iteration,
                    outer_iterations=self.parameter.iterations,
                )

            if self.parameter.save_r2:
                test_x = torch.tensor(self.test_data.get_input_data().values)
                observed_pred = surrogate.predict(test_x.to(torch.float32))

                exact_y = self.test_data.get_output_data().values

                df = gp_metrics(
                    exact_y=exact_y.flatten(),
                    observed_pred=observed_pred,
                )

                log_prob = -.5 * (np.log(2 * np.pi) + np.log(observed_pred.variance)
                                  + ((torch.tensor(exact_y.flatten()) - observed_pred.mean) /
                                     observed_pred.stddev) ** 2)
                TLL = log_prob.mean().item()

                self.save_r2_progress(
                    r2=df['2']['R^2_p'],
                    mse=df['2']['mean p-error'],
                    TLL=TLL,
                    jobnumber=jobnumber
                )

            model = surrogate.model

        # Build acquisition function
        if self.parameter.acquisition.__name__ == 'MeanStdAcqCombination':
            self.parameter.acquisition_hyperparameters.base_acq = self.parameter.acquisition_hyperparameters.base_acq_class(
                surrogate_list=surrogate_list,
                model=model,
                **self.parameter.acquisition_hyperparameters.__dict__
            )

        # Select new design parameter candidate
        new_x_scaled, acquisition = self._select_new_candidate(
            function=function,
            surrogate=surrogate,
            jobnumber=jobnumber,
            iteration=iteration,
            samples_bounds=samples_bounds,
        )

        # Undo normalization of the input training data
        self.inverse_scale_input(bounds=function.scale_bounds)
        # Undo standardization of the output training data
        self.inverse_scale_output()
        # Undo standardization of the best objective value
        self.parameter.acquisition_hyperparameters.best_f = float(self.scaler.inverse_transform(
            np.array(
                [[self.parameter.acquisition_hyperparameters.best_f]]
            )
        ))

        # Calculate candidate objective
        lower, upper = function.scale_bounds.T
        new_x = new_x_scaled * (upper - lower) + lower
        new_obj = function(new_x)  # EXPENSIVE!

        if self.parameter.verbose_outer_loop:
            utils.plot_gpr_acquisition(
                dimensionality=self.dimensionality,
                scaler=self.scaler,
                train_data=self.train_data,
                parameter=self.parameter,
                function=function,
                iteration=iteration,
                samples_bounds=samples_bounds,
                surrogate=surrogate,
                new_x=new_x,
                new_obj=new_obj,
                acquisition=acquisition if self.parameter.hyperparameter_selection == 'fixed' else None,
                plot_outer=True,
            )

        if self.parameter.save_progress:
            self.path = self.save_progress(
                new_x=new_x,
                new_obj=new_obj,
                jobnumber=jobnumber,
            )

        if self.parameter.plot_mll:
            utils.plot_mll(
                copy.deepcopy(model),
                torch.tensor(self.train_data.get_input_data().values),
                torch.tensor(
                    self.train_data.get_output_data().values.flatten())
            )

        return new_x, new_obj, surrogate, acquisition, self.scaler

    def iterate(self, iterations: int, function: Function, jobnumber: int,
                samples_bounds=None,):
        """Calls the update_step function multiple times.

        Parameters
        ----------
        iterations
            number of iterations
        function
            objective function to evaluate
        """

        self._initialize_selection()

        self.parameter.iterations = iterations

        if self.parameter.save_r2:
            self._test_train_split()
        else:
            self.train_data = self.data

        self.n_check = int(len(self.train_data))
        if self.parameter.save_progress:
            self.path = self.save_progress(
                jobnumber=jobnumber,
            )

        start = time.time()
        for i in range(iterations):

            print()
            logging.info("job %d iteration %d / %d" %
                         (jobnumber, i + 1, iterations))

            self._update_selection()

            # Perform the update step
            x, y, surrogate, acquisition, scaler = self.update_step(
                function=function,
                jobnumber=jobnumber,
                iteration=i,
                samples_bounds=samples_bounds,
            )

            # # Error tolerance threshold
            # _, y_min = function.base_fun.get_global_minimum(
            #     d=self.dimensionality)

            # best_abs_diff = self.data.get_output_data().min().values - y_min
            # worst_abs_diff = self.data.get_output_data().max().values - y_min

            # print(float(best_abs_diff / worst_abs_diff))

            # if float(best_abs_diff / worst_abs_diff) < 0.05:
            #     logging.info("job %d iteration %d / %d: threshold reached." %
            #                  (jobnumber, i + 1, iterations))
            #     break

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
                opt_val = self.train_data.get_output_data().values.max()
            else:
                flip = -1
                opt_val = self.train_data.get_output_data().values.min()

            # Perform actions based on new optimum found
            if bool(flip * float(y) > flip * opt_val):
                logging.info(
                    'job %d iteration %d / %d New optimum found x = %s, y = %s.' % (jobnumber, i + 1, iterations, x.tolist(), y.item()))

                self.parameter.acquisition_hyperparameters.stagnation = 0
                self.parameter.acquisition_hyperparameters.penalty = self._calculate_penalty()

                self._improvement_selection()

            else:
                self.parameter.acquisition_hyperparameters.stagnation += 1

            try:
                function.iteration_number += 1
            except:
                pass

            # self.add_iteration_to_data(x, y)
            self.train_data.add_numpy_arrays(input=x, output=y)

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
            ExpectedImprovement,
            ProbabilityOfImprovement,
            UpperConfidenceBound,
        ]

        if self.parameter.hyperparameter_selection == "multinomial":
            self.parameter.acquisition_hyperparameters.log = True

            self.parameter.acq_probs = self.parameter.acq_weights / \
                np.sum(self.parameter.acq_weights)
            self.parameter.acq_index = np.random.multinomial(
                1, self.parameter.acq_probs).argmax()
            acq_choice = acqs[self.parameter.acq_index]

            kernel_probs = self.parameter.kernel_weights / \
                np.sum(self.parameter.kernel_weights)
            self.parameter.kernel_index = np.random.multinomial(
                1, kernel_probs).argmax()
            kernel_choice = kernels[self.parameter.kernel_index]

        if self.parameter.hyperparameter_selection == "random":
            self.parameter.acquisition_hyperparameters.log = True
            acq_choice = np.random.choice(acqs)
            kernel_choice = np.random.choice(kernels)

        if self.parameter.hyperparameter_selection in ["multinomial", "random"]:
            self.parameter.acquisition = acq_choice
            if acq_choice.__name__ == 'UpperConfidenceBound':
                self.parameter.acquisition_hyperparameters.beta = (
                    self.parameter.acquisition_hyperparameters.maximize * 2 - 1) * 2.
            else:
                self.parameter.acquisition_hyperparameters.beta = 0.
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
                self.parameter.acquisition = MeanStdCombination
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
