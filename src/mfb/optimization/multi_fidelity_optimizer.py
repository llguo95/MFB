"""Multi-fidelity function optimizer
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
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

# Locals
from ..machinelearning.acquisition_functions import VFExpectedImprovement, VFProbabilityOfImprovement, VFUpperConfidenceBound
from ..machinelearning.gpr import Cokgj, Cokgj_Parameters, Sogpr, Sogpr_Parameters
from ..optimization.acquisition_optimizer import Acquisition_Parameters, optimize_multifidelity_acquisition
from ..sampling.sobolsequence_torch import SobolSequence_torch
from ..functions.function import MultiFidelityFunction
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
    # visualize_gp: bool = False
    visualize_iteration: bool = False
    history_file_name: str = 'history'
    regressor_hyperparameters_sogpr: Any = Sogpr_Parameters(
        opt_algo_kwargs=dict(lr=0.1)
    )
    # multinomial: bool = False
    hyperparameter_selection: str = "fixed"
    bma: bool = False


@dataclass
class MFBayesianOptimizationTorch(f3dasm.optimization.Optimizer):
    """Multi-fidelity Bayesian optimization implementation
    """

    # Data class attributes
    multifidelity_function: MultiFidelityFunction = None
    parameter: MFBayesianOptimizationTorch_Parameters = \
        MFBayesianOptimizationTorch_Parameters()

    def scale_output(self):
        """Method to scale the GP training output data by fidelity
        and return the scaler objects.
        """
        scalers = []
        for fidelity_data in self.data:
            scaler = StandardScaler()
            fidelity_data.data.data['output'] = scaler.fit_transform(
                fidelity_data.data.data['output'].values
            )
            scalers.append(scaler)
        return scalers

    def inverse_scale_output(self):
        """Method to undo the scaling given a fitted scaler per fidelity.
        """
        for i, fidelity_data in enumerate(self.data):
            fidelity_data.data.data['output'] = \
                self.scalers[i].inverse_transform(
                fidelity_data.data.data['output'].values
            )

    def update_step(
            self, multifidelity_function: MultiFidelityFunction
    ) -> None:
        """Update step for multi-fidelity Bayesian optimization.

        Args:
            multifidelity_function (MultiFidelityFunction): multi-fidelity
                function to optimize

        Returns:
            Tuple of optimized values (input, output, cost, fidelity)
        """
        # Update best output value found so far if applicable
        if self.parameter.acquisition_hyperparameters.best_f is not None:
            best_f_old = self.parameter.acquisition_hyperparameters.best_f

            if self.parameter.acquisition_hyperparameters.maximize:
                best_f_new = np.amax(self.data[1].data.data['output'].values)
                self.parameter.acquisition_hyperparameters.best_f = np.amax(
                    [best_f_old, best_f_new])
            else:
                best_f_new = np.amin(self.data[1].data.data['output'].values)
                self.parameter.acquisition_hyperparameters.best_f = np.amin(
                    [best_f_old, best_f_new])

        # Specify single design and corresponding dimensionality for regressor
        design = self.data[0].design
        self.dimensionality = len(design.input_space)

        # Scale output training data
        self.scalers = self.scale_output()

        # Transform best high-fidelity objective value
        self.parameter.acquisition_hyperparameters.best_f = float(self.scalers[1].transform(
            np.array([[self.parameter.acquisition_hyperparameters.best_f]])
        ))

        # Building training data object to train the regressor
        train_data = []
        for fidelity_data in self.data:
            train_fidelity_data = f3dasm.ExperimentData(design=design)
            train_fidelity_data.data.add(
                data=fidelity_data.data.data.drop(
                    ('input', 'fidelity'), axis=1
                ))
            train_data.append(train_fidelity_data)

        # Building the multi-output GP regressor
        regressor = self.parameter.regressor(
            train_data=train_data,
            design=design,
            parameter=self.parameter.regressor_hyperparameters,
        )

        # Undo the training output scaling
        self.inverse_scale_output()

        if self.parameter.regressor.__name__ == 'MultitaskGPR':
            # Build and train single-fidelity GP regressor on low fidelity
            # in the case of multi-task GPR
            regressor_lf = Sogpr(
                train_data=train_data[0],
                design=design,
                parameter=self.parameter.regressor_hyperparameters_sogpr
            )
            surrogate_lf = regressor_lf.train()

        # Train multi-fidelity GP regressor to get surrogate
        surrogate = regressor.train()

        # Define sampler needed to evaluate preditive means
        sampler = SobolSequence_torch(design=design)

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
                observed_pred_lf = surrogate_lf.predict(
                    test_x.to(torch.float32))
                model_lf = surrogate_lf.model

        # Calculate high-to-low fidelity cost ratio
        cr = multifidelity_function.costs[1] / multifidelity_function.costs[0]

        # Build the multi-fidelity acquisition function
        acquisition = self.parameter.acquisition(
            model=surrogate.model,
            model_lf=model_lf,
            mean=[observed_pred_lf.mean, observed_pred_hf.mean],
            cr=cr,
            **self.parameter.acquisition_hyperparameters.__dict__,
        )

        # Optimize the multi-fidelity acquisition and return new values
        new_x, cost, fid = optimize_multifidelity_acquisition(
            multifidelity_acq_f=acquisition,
            multifidelity_function=multifidelity_function,
            dimensionality=self.dimensionality,
        )

        # Calculate candidate objective (potentially expensive)
        fun_eval = multifidelity_function.fidelity_functions[fid]
        lower, upper = fun_eval.scale_bounds.T
        new_x_unscaled = new_x * (upper - lower) + lower

        new_obj = fun_eval(new_x_unscaled)

        return new_x, new_obj, cost, fid, surrogate, surrogate_lf, acquisition, self.scalers

    def recommend(self, multifidelity_function, data_list):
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
        data_lf, data_hf = data_list
        data_lf_df = data_lf.data.data.drop(('input', 'fidelity'), axis=1)
        data_hf_df = data_hf.data.data.drop(('input', 'fidelity'), axis=1)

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
        logging.info(
            "x_lf_rec_unscaled at recommender %s" % str(
                x_lf_rec_unscaled)
        )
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

        # Initialize cost
        cumulative_cost = 0

        # Record initial DoE
        history_data_values = np.vstack(
            [fidelity_data.data.data.values for fidelity_data in self.data])

        kernel_weights = np.array([1] * 3)
        acq_weights = np.array([1] * 3)

        stagnation = [0., 0.]
        stagnation_penalty = [
            self._calculate_penalty(fid=fid) for fid in [0, 1]]

        self.parameter.acquisition_hyperparameters.stagnation = stagnation
        self.parameter.acquisition_hyperparameters.penalty = stagnation_penalty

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

                # Setting kernel and acquisition
                acq_index, kernel_index = self._set_bo_hyperparameters(
                    acq_weights, kernel_weights
                )

                # Perform the update step
                x, y, cost, fid, surrogate, surrogate_lf, acquisition, scalers = self.update_step(
                    multifidelity_function=multifidelity_function
                )

                # Visualization
                if self.parameter.visualize_iteration:
                    if hasattr(multifidelity_function.fidelity_functions[1], 'base_fun'):
                        function_plot = multifidelity_function.fidelity_functions[1].base_fun
                    else:
                        function_plot = multifidelity_function.fidelity_functions[1]
                    plot_iteration(function=function_plot, train_data=self.data, surrogate=surrogate, surrogate_lf=surrogate_lf, acquisition=acquisition,
                                   scaler=scalers, iteration=i,)

                # Set parameters based on maximization or minimization problem
                if self.parameter.acquisition_hyperparameters.maximize:
                    flip = 1
                    opt_val = self.data[fid].get_output_data().values.max()
                else:
                    flip = -1
                    opt_val = self.data[fid].get_output_data().values.min()

                # Perform actions based on new optimum found
                if bool(flip * float(y) > flip * opt_val):
                    acq_weights[acq_index] += 1
                    kernel_weights[kernel_index] += 1

                    stagnation[fid] = 0
                    stagnation_penalty[fid] = self._calculate_penalty(fid=fid)

                    stagnation[1 - fid] += cost

                    print()
                    print('Better optimum found (fid = %d)!' % fid)
                    # print('stagnation_penalty = %s' % str(stagnation_penalty))

                else:
                    # for fid_val in [0, 1]:
                    #     stagnation[fid_val] += cost
                    stagnation[fid] += cost

                self.parameter.acquisition_hyperparameters.stagnation = stagnation
                self.parameter.acquisition_hyperparameters.penalty = stagnation_penalty

                # print('stagnation', stagnation)

                # Construct and save updated DoE history
                new_history_data_value = np.hstack(
                    (fid, x.flatten(), y.flatten()))
                history_data_values = np.vstack(
                    (history_data_values, new_history_data_value))
                history_df = pd.DataFrame(
                    columns=self.data[0].data.data.columns,
                    data=history_data_values)

                try:
                    # jobnumber = multifidelity_function.fidelity_functions[0].jobnumber
                    for function in self.multifidelity_function.fidelity_functions:
                        function.iteration_number = i + 1
                except:
                    # jobnumber = 999999
                    pass

                history_df.to_csv('history_mf.csv')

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
        x_rec, y_rec = self.recommend(multifidelity_function, self.data)

        if self.parameter.hyperparameter_selection == "multinomial":
            logging.info('job %d acquisition weights %s' %
                         (jobnumber, str(acq_weights)))
            logging.info('job %d kernel weights %s' %
                         (jobnumber, str(kernel_weights)))

        end = time.time()
        logging.info('job %d MF optimization time = %.3f' %
                     (jobnumber, (end - start)))

        # self.data = [self.data, x_rec, y_rec]
        self.data = dict(
            history=history_df,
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
        self.data[fid].add_numpy_arrays(
            input=np.hstack(([[fid]], x)), output=y
        )

    def _calculate_penalty(self, fid):
        min_data = self.data[fid].get_output_data().min().values
        mean_data = self.data[fid].get_output_data().mean().values
        std_data = self.data[fid].get_output_data().std().values
        stagnation_penalty = self.parameter.acquisition_hyperparameters.beta * \
            (mean_data - min_data) / std_data

        return stagnation_penalty

    def _set_bo_hyperparameters(self, acq_weights, kernel_weights):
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

        acq_probs = acq_weights / np.sum(acq_weights)
        acq_index = np.random.multinomial(1, acq_probs).argmax()

        if self.parameter.hyperparameter_selection == "multinomial":
            acq_choice = acqs[acq_index]
        elif self.parameter.hyperparameter_selection == "random":
            acq_choice = np.random.choice(acqs)

        kernel_probs = kernel_weights / np.sum(kernel_weights)
        kernel_index = np.random.multinomial(1, kernel_probs).argmax()

        if self.parameter.hyperparameter_selection == "multinomial":
            kernel_choice = kernels[kernel_index]
        elif self.parameter.hyperparameter_selection == "random":
            kernel_choice = np.random.choice(kernels)

        if self.parameter.hyperparameter_selection in ["multinomial", "random"]:
            self.parameter.acquisition = acq_choice
            self.parameter.regressor_hyperparameters.kernel = gpytorch.kernels.ScaleKernel(
                kernel_choice()
            )

        return acq_index, kernel_index
