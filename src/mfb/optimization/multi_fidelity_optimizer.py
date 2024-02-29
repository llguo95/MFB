"""Multi-fidelity function optimizer
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
import os
import time
from typing import Any
import logging
import gpytorch

# Third-party
import numpy as np
import pandas as pd
import f3dasm
import torch
from sklearn.preprocessing import StandardScaler
from scipy.spatial import distance_matrix

# Locals
from ..machinelearning.dataset_to_model import dataset_to_informed_surrogate
from ..machinelearning.acquisition_functions import MeanStdCombination, VFExpectedImprovement, VFProbabilityOfImprovement, VFUpperConfidenceBound
from ..machinelearning.gpr import Cokgj, Cokgj_Parameters, Sogpr, Sogpr_Parameters
from ..optimization.acquisition_optimizer import Acquisition_Parameters, optimize_multifidelity_acquisition
from ..sampling.sobolsequence_torch import SobolSequence_torch
from ..functions.function import MultiFidelityFunction
from ..utils import gp_metrics, plot_ada_input, plot_iteration


#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'Martin van der Schelling']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


@dataclass
class MFBayesianOptimizationTorch_Parameters(
    f3dasm.optimization.optimizer.OptimizerParameters
):
    """Hyperparameters for MFBayesianOptimizationTorch optimizer
    """

    regressor: Any = Cokgj
    acquisition: Any = VFUpperConfidenceBound

    regressor_hyperparameters: Any = Cokgj_Parameters()
    acquisition_hyperparameters: Acquisition_Parameters = \
        Acquisition_Parameters()
    n_init: int = 10
    visualize_iteration: bool = False
    history_file_name: str = 'history'
    regressor_hyperparameters_sogpr: Any = Sogpr_Parameters(
        opt_algo_kwargs=dict(lr=0.1)
    )
    hyperparameter_selection: str = "fixed"
    bma: bool = False
    save_progress: bool = True
    save_r2: bool = False
    gp_initialization: bool = False
    input_distance_threshold_lf: float = 'no_threshold'
    input_distance_threshold_end_lf: float = 'fixed_threshold'
    input_distance_threshold: float = 'no_threshold'
    input_distance_threshold_end: float = 'fixed_threshold'
    iterations: int = None


@dataclass
class MFBayesianOptimizationTorch(f3dasm.optimization.Optimizer):
    """Multi-fidelity Bayesian optimization implementation
    """

    # Data class attributes
    multifidelity_function: MultiFidelityFunction = None
    parameter: MFBayesianOptimizationTorch_Parameters = \
        MFBayesianOptimizationTorch_Parameters()

    def scale_input(self, bounds):
        """Method to scale the GP training input data by fidelity by the given bounds.
        """
        lower, upper = bounds.T
        for fidelity_data in self.train_data:
            fidelity_data.data.data['input'] = (
                fidelity_data.get_input_data() - lower) / (upper - lower)

    def inverse_scale_input(self, bounds):
        """Method to scale the GP training input data by fidelity by the given bounds.
        """
        lower, upper = bounds.T
        for fidelity_data in self.train_data:
            fidelity_data.data.data['input'] = fidelity_data.get_input_data(
            ) * (upper - lower) + lower

    def scale_output(self):
        """Method to scale the GP training output data by fidelity
        and return the scaler objects.
        """
        scalers = []
        for fidelity_data in self.train_data:
            scaler = StandardScaler()
            fidelity_data.data.data['output'] = scaler.fit_transform(
                fidelity_data.data.data['output'].values
            )
            scalers.append(scaler)
        return scalers

    def inverse_scale_output(self):
        """Method to undo the scaling given a fitted scaler per fidelity.
        """
        for i, fidelity_data in enumerate(self.train_data):
            fidelity_data.data.data['output'] = \
                self.scalers[i].inverse_transform(
                fidelity_data.data.data['output'].values
            )

    def save_progress(self, jobnumber, fid=None, new_x=None, new_obj=None,):
        """Method to update and save *unscaled* Bayesian optimization progress.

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
            history_input = np.vstack(
                [fidelity_data.get_input_data()
                 for fidelity_data in self.train_data]
            )

            history_output = np.vstack(
                [fidelity_data.get_output_data()
                 for fidelity_data in self.train_data]
            )

            history_fid = np.hstack(
                [fidelity * np.ones(len(fidelity_data))
                 for fidelity, fidelity_data in enumerate(self.train_data)]
            )[:, None]

            history_fid_input = np.hstack(
                (history_fid, history_input))

            if fid is not None and new_x is not None and new_obj is not None:
                # Append the new values to existing DoE
                updated_history = np.vstack(
                    (
                        np.hstack((history_fid_input, history_output)),
                        np.hstack(([[fid]], new_x, new_obj))
                    )
                )
            else:
                updated_history = np.hstack(
                    (history_fid_input, history_output))

            columns = self.train_data[0].data.data.columns
            new_columns = [('input', 'fidelity'), *columns]

            df = pd.DataFrame(
                columns=pd.MultiIndex.from_tuples(new_columns), data=updated_history
            )
        else:
            df = pd.read_csv(path + '.csv', header=[0, 1], index_col=0)
            df.loc[len(df.index)] = np.hstack(
                ([[fid]], new_x, new_obj)
            ).flatten()
        df.to_csv(path + '.csv')

        return path

    def save_hyperparameter_progress(self, acquisition_name, fid, jobnumber, threshold=None, threshold_met=None,):
        if not os.path.exists('acquisition_histories'):
            os.mkdir('acquisition_histories')
        if not os.path.exists('acquisition_histories/acquisition_history_%d.csv' % jobnumber):
            if threshold is None:
                df = pd.DataFrame(
                    columns=['fidelity', 'Acquisition'], data=[(fid, acquisition_name)]
                )
            else:
                df = pd.DataFrame(
                    columns=['fidelity', 'Acquisition', 'Threshold', 'Threshold met'], data=[(fid, acquisition_name, threshold, threshold_met)]
                )
        else:
            df = pd.read_csv(
                'acquisition_histories/acquisition_history_%d.csv' % jobnumber, index_col=0)
            if threshold is None:
                df.loc[len(df.index)] = [fid, acquisition_name]
            else:
                df.loc[len(df.index)] = [fid, acquisition_name,
                                         threshold, threshold_met]
        df.to_csv(
            'acquisition_histories/acquisition_history_%d.csv' % jobnumber)

    def save_r2_progress(self, r2, mse, jobnumber):
        if not os.path.exists('r2_histories'):
            os.mkdir('r2_histories')
        if not os.path.exists('r2_histories/r2_history_%d.csv' % jobnumber):
            df = pd.DataFrame(
                columns=['r2', 'mse'], data=[(r2, mse)]
            )
        else:
            df = pd.read_csv(
                'r2_histories/r2_history_%d.csv' % jobnumber, index_col=0)
            df.loc[len(df.index)] = np.hstack((r2, mse))
        df.to_csv(
            'r2_histories/r2_history_%d.csv' % jobnumber)

    def _vf_weights(self, mean_list):
        """Helper method to calculate VF weights.
        """
        sample_mean_lf = torch.mean(mean_list[0])
        sample_std_lf = torch.std(mean_list[0])
        sample_mean_hf = torch.mean(mean_list[1])
        sample_std_hf = torch.std(mean_list[1])

        a1 = sample_mean_hf / sample_std_hf
        a2 = sample_mean_lf / sample_std_lf

        omega_1 = a1 / (a1 + a2)
        omega_2 = a2 / (a1 + a2)

        return omega_1, omega_2

    def _select_new_candidate(self, surrogate, model_lf, vf_weights, cr, jobnumber, iteration):
        if self.parameter.input_distance_threshold == 'no_threshold' and self.parameter.input_distance_threshold_lf == 'no_threshold' or self.parameter.hyperparameter_selection == 'fixed':
            acquisition = self.parameter.acquisition(
                model=surrogate.model,
                model_lf=model_lf,
                vf_weights=vf_weights,
                cr=cr,
                **self.parameter.acquisition_hyperparameters.__dict__,
            )

            # Optimize the multi-fidelity acquisition and return new values
            new_x, cost, fid = optimize_multifidelity_acquisition(
                multifidelity_acq_f=acquisition,
                multifidelity_function=self.multifidelity_function,
                dimensionality=self.dimensionality,
                optimizer_type=self.parameter.acquisition_hyperparameters.optimizer_type
            )

            if self.parameter.hyperparameter_selection != 'fixed':
                self.save_hyperparameter_progress(
                    acquisition_name=self.parameter.acquisition.__name__,
                    fid=fid,
                    jobnumber=jobnumber,
                )
        else:
            if self.parameter.input_distance_threshold == 'no_threshold':
                self.parameter.input_distance_threshold = np.inf
            else:
                self.parameter.input_distance_threshold = float(
                    self.parameter.input_distance_threshold
                )

            if self.parameter.input_distance_threshold_lf == 'no_threshold':
                self.parameter.input_distance_threshold_lf = np.inf
            else:
                self.parameter.input_distance_threshold_lf = float(
                    self.parameter.input_distance_threshold_lf
                )

            exploitation_scores = []
            new_x_candidates = []
            acquisition_classes = [
                VFExpectedImprovement,
                VFUpperConfidenceBound,
                VFProbabilityOfImprovement,
            ]

            # Loop over all belief model types to obtain design parameter candidates
            for acquisition_class in acquisition_classes:
                if acquisition_class.__name__ == "VFUpperConfidenceBound":
                    self.parameter.acquisition_hyperparameters.beta = (
                        self.parameter.acquisition_hyperparameters.maximize * 2 - 1) * 2.
                else:
                    self.parameter.acquisition_hyperparameters.beta = 0.
                acquisition = self.parameter.acquisition(
                    model=surrogate.model,
                    model_lf=model_lf,
                    vf_weights=vf_weights,
                    cr=cr,
                    **self.parameter.acquisition_hyperparameters.__dict__,
                )

                # Determine new points to be added to GP training data
                new_x, cost, fid = optimize_multifidelity_acquisition(
                    multifidelity_acq_f=acquisition,
                    multifidelity_function=self.multifidelity_function,
                    dimensionality=self.dimensionality,
                    optimizer_type=self.parameter.acquisition_hyperparameters.optimizer_type
                )
                new_x_candidates.append(new_x)

                if fid == 0:
                    input_values = self.train_data[0].get_input_data().values
                else:
                    input_values = self.train_data[1].get_input_data().values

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

                exploitation_scores.append((fid, exploitation_score))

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

            if self.parameter.input_distance_threshold_end_lf in ['fixed_threshold', 'adaptive_threshold']:
                threshold_lf = self.parameter.input_distance_threshold_lf
            else:
                self.parameter.input_distance_threshold_end_lf = float(
                    self.parameter.input_distance_threshold_end_lf
                )
                threshold_lf = iteration / self.parameter.iterations * \
                    self.parameter.input_distance_threshold_end_lf + \
                    (1 - iteration / self.parameter.iterations) * \
                    self.parameter.input_distance_threshold_lf

            if self.dimensionality == 2 and self.parameter.visualize_iteration:
                plot_ada_input(
                    x=input_values[:, 0],
                    y=input_values[:, 1],
                    threshold=threshold,
                    dist_median=dist_median,
                    new_x_candidates=new_x_candidates
                )

            # Accept acquisition candidates based on exploitation scores and threshold
            accepted_indices = (
                np.array(exploitation_scores)[:, 1] < threshold
            ) + (
                np.array(exploitation_scores)[:, 0] < threshold_lf
            )

            accepted_candidates = np.array(new_x_candidates)[
                accepted_indices]
            accepted_acquisition_classes = np.array(
                acquisition_classes)[accepted_indices]

            if len(accepted_candidates) != 0:
                # Select candidate randomly from accepted candidates
                if self.parameter.hyperparameter_selection == 'multinomial':
                    accepted_probs = self.parameter.acq_probs[accepted_indices] / np.sum(
                        self.parameter.acq_probs[accepted_indices])
                    new_x_index = np.random.multinomial(
                        1, accepted_probs).argmax()
                elif self.parameter.hyperparameter_selection == 'random':
                    new_x_index = np.random.choice(
                        range(len(accepted_candidates))
                    )
                fid = exploitation_scores[new_x_index][0]
                self.save_hyperparameter_progress(
                    acquisition_name=accepted_acquisition_classes[new_x_index].__name__,
                    fid=fid,
                    jobnumber=jobnumber,
                    threshold=[threshold_lf, threshold][fid],
                    # threshold=threshold,
                    threshold_met=True,
                    # threshold_met=['NA', True][fid],
                )
                new_x = accepted_candidates[new_x_index]

                if fid == 0 and self.parameter.input_distance_threshold_end_lf == 'adaptive_threshold':
                    threshold_lf -= .05

                if fid == 1 and self.parameter.input_distance_threshold_end == 'adaptive_threshold':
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
                fid = exploitation_scores[new_x_index][0]
                self.save_hyperparameter_progress(
                    acquisition_name=acquisition_classes[new_x_index].__name__,
                    fid=exploitation_scores[new_x_index][0],
                    jobnumber=jobnumber,
                    threshold=[threshold_lf, threshold][fid],
                    # threshold=threshold,
                    threshold_met=False,
                    # threshold_met=['NA', False][fid],
                )
                new_x = new_x_candidates[new_x_index]

                if fid == 0 and self.parameter.input_distance_threshold_end_lf == 'adaptive_threshold':
                    threshold_lf += .05

                if fid == 1 and self.parameter.input_distance_threshold_end == 'adaptive_threshold':
                    threshold += .05

            if self.parameter.input_distance_threshold_end in ['fixed_threshold', 'adaptive_threshold']:
                self.parameter.input_distance_threshold = threshold

            if self.parameter.input_distance_threshold_end_lf in ['fixed_threshold', 'adaptive_threshold']:
                self.parameter.input_distance_threshold_lf = threshold_lf

        return new_x, cost, fid

    def _test_train_split(self, n_splits=[5, 5]):
        self.train_data = []
        self.test_data = []
        for fidelity_data, fidelity_n_splits in zip(self.data, n_splits):
            input_data_values = fidelity_data.get_input_data().values
            output_data_values = fidelity_data.get_output_data().values

            n_test = len(input_data_values) // fidelity_n_splits
            train_input_data_values = input_data_values[n_test:]
            train_output_data_values = output_data_values[n_test:]
            train_data = f3dasm.ExperimentData(design=fidelity_data.design)
            train_data.add_numpy_arrays(
                input=train_input_data_values, output=train_output_data_values)

            test_input_data_values = input_data_values[:n_test]
            test_output_data_values = output_data_values[:n_test]
            test_data = f3dasm.ExperimentData(design=fidelity_data.design)
            test_data.add_numpy_arrays(
                input=test_input_data_values, output=test_output_data_values)

            self.train_data.append(train_data)
            self.test_data.append(test_data)

    def update_step(
            self, multifidelity_function: MultiFidelityFunction,
            jobnumber: int = None, iteration: int = None, samples_bounds=None,
    ) -> None:
        """Update step for multi-fidelity Bayesian optimization.

        Args:
            multifidelity_function (MultiFidelityFunction): multi-fidelity
                function to optimize

        Returns:
            Tuple of optimized values (input, output, cost, fidelity)
        """

        regression_covar_base_name = None
        fix_name_value_list = []
        state_dict = None

        # Initialize Gaussian process
        if int(np.sum([len(fidelity_data) for fidelity_data in self.train_data])) == self.n_check and self.parameter.gp_initialization:
            logging.info('job %d: initializing GP (total of %d training data points).' % (
                jobnumber, self.n_check))
            self.n_check = int(self.n_check * 1.5)
            _, state_dict = dataset_to_informed_surrogate(
                regression_type=self.parameter.regressor.__name__,
                path=self.path,
                data_bounds=samples_bounds,
                n_regression_seeds=1,
                n_splits=[
                    min(5, len(self.train_data[0]) // 2),
                    min(5, len(self.train_data[1]) // 2)
                ],
            )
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
            if self.parameter.regressor.__name__ == 'Cokgj':
                self.parameter.regressor_hyperparameters.kernel = torch.nn.ModuleList([
                    gpytorch.kernels.ScaleKernel(regression_covar_base_class(
                        ard_num_dims=1)),
                    gpytorch.kernels.ScaleKernel(regression_covar_base_class(
                        ard_num_dims=1)),
                ])
            else:
                self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
                    regression_covar_base_class(
                        ard_num_dims=1)
                )

        # Update best output values found so far
        best_f_old = self.parameter.acquisition_hyperparameters.best_f
        for fidelity, fidelity_data in enumerate(self.train_data):
            if self.parameter.acquisition_hyperparameters.maximize:
                best_f_new_fidelity = float(
                    fidelity_data.get_output_data().max().values
                )
                self.parameter.acquisition_hyperparameters.best_f[fidelity] = np.amax(
                    [best_f_old[fidelity], best_f_new_fidelity]
                )
            else:
                best_f_new_fidelity = float(
                    fidelity_data.get_output_data().min().values
                )
                self.parameter.acquisition_hyperparameters.best_f[fidelity] = np.amin(
                    [best_f_old[fidelity], best_f_new_fidelity]
                )

        # Specify single design and corresponding dimensionality for regressor
        self.dimensionality = len(self.train_data[0].design.input_space)

        # Normalize input training data
        self.scale_input(
            bounds=multifidelity_function.fidelity_functions[0].scale_bounds)
        # Standardize output training data
        self.scalers = self.scale_output()
        # Standardize best objective values
        self.parameter.acquisition_hyperparameters.best_f = [
            float(
                self.scalers[fidelity].transform(
                    np.array(
                        [[self.parameter.acquisition_hyperparameters.best_f[fidelity]]]
                    )
                )
            )
            for fidelity in range(len(self.train_data))
        ]

        # # Building training data object to train the regressor
        # train_data = []
        # for fidelity_data in self.data:
        #     train_fidelity_data = f3dasm.ExperimentData(design=design)
        #     train_fidelity_data.data.add(
        #         data=fidelity_data.data.data.drop(
        #             ('input', 'fidelity'), axis=1
        #         ))
        #     train_data.append(train_fidelity_data)

        # Building the multi-output GP regressor
        regressor = self.parameter.regressor(
            # train_data=train_data,
            train_data=self.train_data,
            design=self.train_data[0].design,
            parameter=self.parameter.regressor_hyperparameters,
        )

        if self.parameter.regressor.__name__ == 'MultitaskGPR':
            # Build and train single-fidelity GP regressor on low fidelity
            # in the case of multi-task GPR
            regressor_lf = Sogpr(
                train_data=self.train_data[0],
                design=self.train_data[0].design,
                parameter=self.parameter.regressor_hyperparameters_sogpr
            )

        # Train multi-fidelity GP regressor(s) to get surrogate(s)
        if self.parameter.regressor.__name__ == 'MultitaskGPR':
            surrogate_lf = regressor_lf.train()
        else:
            surrogate_lf = None

        try:
            # Build and train regressor
            regressor = self.parameter.regressor(
                train_data=self.train_data,
                design=self.train_data[0].design,
                parameter=self.parameter.regressor_hyperparameters,
            )

            surrogate = regressor.train(
                fix_name_value_list=fix_name_value_list,
                state_dict=state_dict,
            )
        except:
            # Build and train (standard) regressor
            logging.info(
                "job %d: bad state dictionary found. Reverting to standard regressor model parameters." % jobnumber
            )
            regressor = self.parameter.regressor(
                train_data=self.train_data,
                design=self.train_data[0].design,
            )

            surrogate = regressor.train()

        if self.parameter.save_r2:
            # # ONLY use for synthetic (cheap) data

            # sampler = SobolSequence_torch(design=self.data[0].design, seed=0)
            # test_x_samples = sampler.get_samples(numsamples=512)
            # test_x = torch.tensor(
            #     test_x_samples.get_input_data().values).to(torch.float32)
            # # observed_pred = surrogate.predict(test_x)
            # observed_pred_hf = surrogate.predict(
            #     [torch.tensor([]), test_x.clone()])

            # exact_y = multifidelity_function.fidelity_functions[1](
            #     test_x_samples.get_input_data().values)  # Expensive!

            test_x = torch.tensor(self.test_data[1].get_input_data().values)
            test_x = [torch.empty(0, self.dimensionality), test_x]
            observed_pred_hf = surrogate.predict(test_x=test_x)

            exact_y = self.test_data[1].get_output_data().values

            df = gp_metrics(
                scaler=self.scalers[1],
                exact_y=exact_y.flatten(),
                observed_pred=observed_pred_hf,
            )

            self.save_r2_progress(
                r2=df['2']['R^2_p'],
                mse=df['2']['mean p-error'],
                jobnumber=jobnumber
            )

        # Define sampler needed to evaluate predictive means
        sampler = SobolSequence_torch(design=self.train_data[0].design)

        test_x = torch.tensor(sampler.get_samples(
            numsamples=500).get_input_data().values)

        # Evaluate predictive means and return appropriate low-fidelity model
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            if self.parameter.regressor.__name__ == 'Cokgj':
                observed_pred_hf = surrogate.predict(
                    [torch.empty(0, self.dimensionality), test_x.clone()])
                observed_pred_lf = surrogate.predict(
                    [test_x.clone(), torch.empty(0, self.dimensionality)])
                model_lf = None
            else:
                observed_pred_hf = surrogate.predict(
                    [torch.tensor([]), test_x.clone()])
                # observed_pred_lf = surrogate_lf.predict(
                #     test_x.to(torch.float32))
                observed_pred_lf = surrogate.predict(
                    [test_x.clone(), torch.tensor([])])
                # model_lf = surrogate_lf.model
                model_lf = None

        # Calculate high-to-low fidelity cost ratio
        cr = multifidelity_function.costs[1] / multifidelity_function.costs[0]

        vf_weights = self._vf_weights(
            mean_list=[observed_pred_lf.mean, observed_pred_hf.mean]
        )

        # Select new design parameter candidate
        new_x_scaled, cost, fid = self._select_new_candidate(
            surrogate=surrogate,
            model_lf=model_lf,
            vf_weights=vf_weights,
            cr=cr,
            jobnumber=jobnumber,
            iteration=iteration,
        )

        # acquisition = self.parameter.acquisition(
        #     model=surrogate.model,
        #     model_lf=model_lf,
        #     vf_weights=vf_weights,
        #     cr=cr,
        #     **self.parameter.acquisition_hyperparameters.__dict__,
        # )

        # # Optimize the multi-fidelity acquisition and return new values
        # new_x, cost, fid = optimize_multifidelity_acquisition(
        #     multifidelity_acq_f=acquisition,
        #     multifidelity_function=multifidelity_function,
        #     dimensionality=self.dimensionality,
        #     optimizer_type=self.parameter.acquisition_hyperparameters.optimizer_type
        # )

        # Undo normalization of the input training data
        self.inverse_scale_input(
            bounds=multifidelity_function.fidelity_functions[0].scale_bounds)
        # Undo standardization of the output training data
        self.inverse_scale_output()
        # Undo standardization of the best objective value
        self.parameter.acquisition_hyperparameters.best_f = [
            float(
                self.scalers[fidelity].inverse_transform(
                    np.array(
                        [[self.parameter.acquisition_hyperparameters.best_f[fidelity]]]
                    )
                )
            )
            for fidelity in range(len(self.train_data))
        ]

        # Calculate candidate objective
        fun_eval = multifidelity_function.fidelity_functions[fid]
        lower, upper = fun_eval.scale_bounds.T
        new_x = new_x_scaled * (upper - lower) + lower
        new_obj = fun_eval(new_x)   # (potentially) EXPENSIVE!

        if self.parameter.save_progress:
            self.path = self.save_progress(
                fid=fid,
                new_x=new_x,
                new_obj=new_obj,
                jobnumber=jobnumber,
            )

        # return new_x, new_obj, cost, fid, surrogate, surrogate_lf, acquisition, self.scalers
        return new_x, new_obj, cost, fid, surrogate, surrogate_lf, self.scalers

    def recommend(self, multifidelity_function):
        """Method to provide high-fidelity design parameter
        and objective value recommendation; mostly used after
        the final MFBO iteration

        Args:
            multifidelity_function: the multi-fidelity function object
                to optimize
            data_list: GP training data

        Returns:
            y_hf_rec: recommended objective value
        """

        # Extract input and output data per fidelity
        data_lf, data_hf = self.train_data
        # data_lf_df = data_lf.data.data.drop(('input', 'fidelity'), axis=1)
        data_lf_df = data_lf.data.data
        # data_hf_df = data_hf.data.data.drop(('input', 'fidelity'), axis=1)
        data_hf_df = data_hf.data.data

        # Extract candidate designs per fidelity

        if self.parameter.acquisition_hyperparameters.maximize:
            x_lf_rec = data_lf_df.iloc[
                data_lf.data.data.output.idxmax()
            ].input.values

            x_hf_rec = data_hf_df.iloc[
                data_hf.data.data.output.idxmax()
            ].input.values
        else:
            x_lf_rec = data_lf_df.iloc[
                data_lf.data.data.output.idxmin()
            ].input.values

            x_hf_rec = data_hf_df.iloc[
                data_hf.data.data.output.idxmin()
            ].input.values

        # Unscale candidate designs
        lower, upper = multifidelity_function.fidelity_functions[0].scale_bounds.T
        x_lf_rec_unscaled = x_lf_rec * (upper - lower) + lower
        x_hf_rec_unscaled = x_hf_rec * (upper - lower) + lower

        # Calculate high-fidelity objective at low-fidelity candidate design (expensive)
        # logging.info(
        #     "x_lf_rec_unscaled at recommender %s" % str(
        #         x_lf_rec_unscaled)
        # )
        y_lf_rec = float(
            multifidelity_function.fidelity_functions[1](x_lf_rec_unscaled)
        )

        # Extract best high-fidelity objective so far
        if self.parameter.acquisition_hyperparameters.maximize:
            y_hf_rec = float(np.amax(data_hf.get_output_data()))
        else:
            y_hf_rec = float(np.amin(data_hf.get_output_data()))

        flip = -1 if self.parameter.acquisition_hyperparameters.maximize else 1

        # Decide on the best recommendation
        if flip * y_lf_rec < flip * y_hf_rec:
            x_rec = x_lf_rec_unscaled
            y_rec = y_lf_rec
        else:
            x_rec = x_hf_rec_unscaled
            y_rec = y_hf_rec

        return x_rec, y_rec

    def iterate(
            self, iterations: int,
            multifidelity_function: MultiFidelityFunction,
            budget: float,
            jobnumber: int,
            samples_bounds=None,
    ):
        """Calls the update_step function multiple times.

        Parameters
        ----------
        iterations
            maximum number of iterations
        multifidelity_function
            multi-fidelity objective function to evaluate
        budget
            a budget threshold to terminate the iterations when it is exceeded
        """

        self._initialize_selection()

        self.parameter.iterations = iterations

        # Initialize cost
        cumulative_cost = 0

        # # Record initial DoE
        # history_data_values = np.vstack(
        #     [fidelity_data.data.data.values for fidelity_data in self.data])

        # kernel_weights = np.array([1] * 3)
        # acq_weights = np.array([1] * 3)

        # stagnation = [0., 0.]
        # stagnation_penalty = [
        #     self._calculate_penalty(fid=fid) for fid in [0, 1]]

        # self.parameter.acquisition_hyperparameters.stagnation = stagnation
        # self.parameter.acquisition_hyperparameters.penalty = stagnation_penalty

        if self.parameter.save_r2:
            n_splits = [
                min(5, len(self.data[0]) // 2),
                min(5, len(self.data[1]) // 2)
            ]
            self._test_train_split(n_splits=n_splits,)
        else:
            self.train_data = self.data

        self.n_check = int(np.sum([len(fidelity_data)
                           for fidelity_data in self.train_data]))
        if self.parameter.save_progress:
            self.path = self.save_progress(
                jobnumber=jobnumber,
            )

        start = time.time()
        for i in range(iterations):

            print()
            logging.info("job %d iteration %d / %d" %
                         (jobnumber, i + 1, iterations))

            # Check if budget has been exceeded
            if cumulative_cost < budget:

                print()
                logging.info("job %d cumulative cost %f / %f" %
                             (jobnumber, cumulative_cost, budget))

                self._update_selection()

                # # Setting kernel and acquisition
                # acq_index, kernel_index = self._set_bo_hyperparameters(
                #     acq_weights, kernel_weights
                # )

                # Perform the update step
                # x, y, cost, fid, surrogate, surrogate_lf, acquisition, scalers = self.update_step(
                x, y, cost, fid, surrogate, surrogate_lf, scalers = self.update_step(
                    multifidelity_function=multifidelity_function,
                    jobnumber=jobnumber,
                    iteration=i,
                    samples_bounds=samples_bounds,
                )

                # Visualization
                if self.parameter.visualize_iteration:
                    if hasattr(multifidelity_function.fidelity_functions[1], 'base_fun'):
                        function_plot = multifidelity_function.fidelity_functions[1].base_fun
                    else:
                        function_plot = multifidelity_function.fidelity_functions[1]
                    plot_iteration(function=function_plot, train_data=self.data, surrogate=surrogate, surrogate_lf=surrogate_lf, acquisition=...,
                                   scaler=scalers, iteration=i,)

                # Set parameters based on maximization or minimization problem
                if self.parameter.acquisition_hyperparameters.maximize:
                    flip = 1
                    opt_val = self.train_data[fid].get_output_data(
                    ).values.max()
                else:
                    flip = -1
                    opt_val = self.train_data[fid].get_output_data(
                    ).values.min()

                # Perform actions based on new optimum found
                if bool(flip * float(y) > flip * opt_val):
                    logging.info(
                        'job %d: new optimum found (fid. = %d).' % (jobnumber, fid))

                    # acq_weights[acq_index] += 1
                    # kernel_weights[kernel_index] += 1

                    # stagnation[fid] = 0
                    # stagnation_penalty[fid] = self._calculate_penalty(fid=fid)

                    # stagnation[1 - fid] += cost

                    # print()
                    # print('Better optimum found (fid = %d)!' % fid)
                    # print('stagnation_penalty = %s' % str(stagnation_penalty))

                    # self.parameter.acquisition_hyperparameters.stagnation = 0
                    # self.parameter.acquisition_hyperparameters.penalty = self._calculate_penalty()

                    self._improvement_selection()

                else:
                    self.parameter.acquisition_hyperparameters.stagnation += 1
                    # for fid_val in [0, 1]:
                    #     stagnation[fid_val] += cost
                    # stagnation[fid] += cost

                # self.parameter.acquisition_hyperparameters.stagnation = stagnation
                # self.parameter.acquisition_hyperparameters.penalty = stagnation_penalty

                # print('stagnation', stagnation)

                # # Construct and save updated DoE history
                # new_history_data_value = np.hstack(
                #     (fid, x.flatten(), y.flatten()))
                # history_data_values = np.vstack(
                #     (history_data_values, new_history_data_value))
                # history_df = pd.DataFrame(
                #     columns=self.data[0].data.data.columns,
                #     data=history_data_values)

                try:
                    # jobnumber = multifidelity_function.fidelity_functions[0].jobnumber
                    for function in self.multifidelity_function.fidelity_functions:
                        function.iteration_number = i + 1
                except:
                    # jobnumber = 999999
                    pass

                # history_df.to_csv('history_mf.csv')

                # Add recommended values into optimizer data structure
                self.add_iteration_to_data(x, y, fid)

                # Update cumulative cost
                cumulative_cost += cost
            else:
                # Stop optimizing when budget has been exceeded
                logging.info(
                    "job %d Cumulative cost has exceeded budget." % jobnumber)
                break

        if cumulative_cost < budget:
            logging.info(
                "job %d Max. no. of iterations reached." % jobnumber)

        # Recommend a high-fidelity design parameter and objective value
        x_rec, y_rec = self.recommend(multifidelity_function)

        # if self.parameter.hyperparameter_selection == "multinomial":
        #     logging.info('job %d acquisition weights %s' %
        #                  (jobnumber, str(acq_weights)))
        #     logging.info('job %d kernel weights %s' %
        #                  (jobnumber, str(kernel_weights)))

        end = time.time()
        logging.info('job %d optimization time = %.3f' %
                     (jobnumber, (end - start)))

        # self.data = [self.data, x_rec, y_rec]
        self.data = dict(
            # history=history_df,
            x_rec=x_rec,
            y_rec=y_rec,
        )

    def add_iteration_to_data(self, x: np.ndarray, y: np.ndarray, fid: int):
        """Add the iteration to the dataframe

        Parameters
        ----------
        x
            input data
        y
            output data
        """
        # TODO: group input columns
        self.train_data[fid].add_numpy_arrays(
            # input=np.hstack(([[fid]], x)), output=y
            input=x, output=y
        )

    def _calculate_penalty(self, fid):
        min_data = self.data[fid].get_output_data().min().values
        mean_data = self.data[fid].get_output_data().mean().values
        std_data = self.data[fid].get_output_data().std().values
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
            VFExpectedImprovement,
            VFProbabilityOfImprovement,
            VFUpperConfidenceBound,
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

    # def _set_bo_hyperparameters(self, acq_weights, kernel_weights):
    #     kernels = [
    #         gpytorch.kernels.RBFKernel,
    #         gpytorch.kernels.MaternKernel,
    #         gpytorch.kernels.RQKernel,
    #     ]

    #     acqs = [
    #         VFExpectedImprovement,
    #         VFProbabilityOfImprovement,
    #         VFUpperConfidenceBound,
    #     ]

    #     acq_probs = acq_weights / np.sum(acq_weights)
    #     acq_index = np.random.multinomial(1, acq_probs).argmax()

    #     if self.parameter.hyperparameter_selection == "multinomial":
    #         acq_choice = acqs[acq_index]
    #     elif self.parameter.hyperparameter_selection == "random":
    #         acq_choice = np.random.choice(acqs)

    #     kernel_probs = kernel_weights / np.sum(kernel_weights)
    #     kernel_index = np.random.multinomial(1, kernel_probs).argmax()

    #     if self.parameter.hyperparameter_selection == "multinomial":
    #         kernel_choice = kernels[kernel_index]
    #     elif self.parameter.hyperparameter_selection == "random":
    #         kernel_choice = np.random.choice(kernels)

    #     if self.parameter.hyperparameter_selection in ["multinomial", "random"]:
    #         self.parameter.acquisition = acq_choice
    #         self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
    #             kernel_choice()
    #         )

    #     return acq_index, kernel_index
