"""Bayesian optimization with Gaussian process regression in PyTorch
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
from typing import Any, Tuple
import logging

# Third-party
import scipy
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
import gpytorch
import f3dasm

# Local
from .multi_fidelity_optimizer import MultiFidelityOptimizer
from ..sampling import SobolSequence_torch
from ..functions import MultiFidelityFunction
from ..machinelearning.acquisition_functions import \
    VFUpperConfidenceBound, UpperConfidenceBound
from ..machinelearning.gpr import \
    Cokgj, Sogpr, Sogpr_Parameters, Cokgj_Parameters
from ..utils import plot_mf_acq


#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'Martin van der Schelling']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


@dataclass
class Acquisition_Parameters():
    """Hyperparameters for Acquisition function"""

    best_f: Any = -np.inf
    beta: float = 0.4
    maximize: bool = False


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
    visualize_gp: bool = False
    save_progress: bool = True
    history_file_name: str = 'history_sf'
    multinomial: bool = False


def optimize_acquisition(acq_f, function, dimensionality=None,):
    """Method to optimize an acquisition function over a given domain.

    Args:
        acq_f (_type_): acquisition function to be optimized
        function (_type_): objective function to evaluate candidate
            design parameter at
        dimensionality (int): domain dimensionality

    Returns:
        new_x:
        new_obj:
        acq_val:
    """
    if dimensionality is None:
        dimensionality = function.dimensionality

    # Minimize acquisition function using scipy
    acq_val_best = -np.inf
    res_best = None
    for _ in range(2 ** (dimensionality - 1)):
        x0 = np.random.rand(dimensionality)
        res = scipy.optimize.minimize(
            fun=lambda x: -acq_f(torch.tensor(x[None, :])),
            x0=x0,
            method='L-BFGS-B',
            bounds=scipy.optimize.Bounds(
                # lb=function.scale_bounds[:, 0], ub=function.scale_bounds[:, 1]),
                lb=np.zeros(dimensionality), ub=np.ones(dimensionality)),
            # options={'disp': False, 'maxfev': 5}
            options={'disp': False, 'eps': 1e-4, 'maxiter': 100, 'maxfun': 10},
            # options={'disp': False, 'eps': 1e-4},
        )
        acq_val = -res.fun
        if acq_val > acq_val_best:
            acq_val_best = acq_val
            res_best = res
            # print(res_best.x[None, :])

    # Extract and return relevant values: candidate design parameter and
    # candidate objective value
    new_x = res_best.x[None, :]
    # if str(acq_val) == 'nan':
    #     acq_val
    # new_obj = function(new_x)
    return new_x, acq_val  # new_obj,


def optimize_multifidelity_acquisition(
        multifidelity_acq_f, multifidelity_function, dimensionality
):
    """Method to optimize a multi-fidelity acquisition function per fidelity.

    Args:
        multifidelity_acq_f (_type_): multi-fidelity acquisition function
            to optimize
        multifidelity_function (_type_): multi-fidelity objective function to
            evaluate candidate design parameter at
        dimensionality (int): domain dimensionality

    Returns:
        new_x_tot: recommended input
        new_obj_tot: recommended output
        cost_tot: cost of recommendation
        fid_tot: recommended fidelity
    """

    # # Set initial acquisition value for maximization
    # acq_val_tot = -torch.inf

    new_x_fids = []
    acq_val_fids = []
    for fid, cost in enumerate(multifidelity_function.costs):

        # Define acquisition function at the selected fidelity
        def acq_f(x):
            return multifidelity_acq_f(x[:, None], fid=fid)

        # Optimize the selected acquisition function
        new_x, acq_val = optimize_acquisition(
            acq_f, multifidelity_function.fidelity_functions[fid],
            dimensionality
        )

        # Collect candidate inputs and corresponding acquisition values
        new_x_fids.append(new_x)
        acq_val_fids.append(acq_val)

        # if str(acq_val) == 'nan':
        #     acq_val = acq_val_tot

        # if acq_val > acq_val_tot:
        #     # If better (higher) acquisition value found, set values
        #     # to be returned
        #     new_x_tot = new_x
        #     # new_obj_tot = new_obj
        #     acq_val_tot = acq_val
        #     cost_tot = cost
        #     fid_tot = fid

        # if acq_val == -torch.inf:
        #     new_x_tot = torch.rand(1, dimensionality)
        #     # new_obj_tot = torch.tensor([[1e6]])
        #     cost_tot = 0
        #     fid_tot = 0

    # Determine which fidelity to evaluate from
    # print()
    # logging.info("acq_val_fids % s" % str(acq_val_fids))
    new_fid = np.argmax(acq_val_fids)
    # print("new_fid", new_fid)

    # Determine the new cost and candidate input
    new_cost = multifidelity_function.costs[new_fid]
    new_x = new_x_fids[new_fid]
    # print("new_x", new_x)

    return new_x, new_cost, new_fid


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

        try:
            history_file_name = self.parameter.history_file_name + \
                '_%d' % function.jobnumber
        except:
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

        # Build and train regressor
        regressor = self.parameter.regressor(
            train_data=self.data,
            design=self.data.design,
            parameter=self.parameter.regressor_hyperparameters,
        )

        # Reverse scale output training data
        self.inverse_scale_output()

        surrogate = regressor.train()

        # Build acquisition function
        acquisition = self.parameter.acquisition(
            model=surrogate.model,
            **self.parameter.acquisition_hyperparameters.__dict__
        )

        if self.parameter.visualize_gp:
            self.plot_gpr(surrogate, function, acq=acquisition)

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

        return new_x, new_obj

    # def iterate(self, iterations: int, function: f3dasm.Function):
    #     """Calls the update_step function multiple times.

    #     Parameters
    #     ----------
    #     iterations
    #         number of iterations
    #     function
    #         objective function to evaluate
    #     """
    #     pass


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
    visualize_gp: bool = False
    history_file_name: str = 'history'
    regressor_hyperparameters_sogpr: Any = Sogpr_Parameters()
    multinomial: bool = False


@dataclass
class MFBayesianOptimizationTorch(MultiFidelityOptimizer):
    """Bayesian optimization implementation from the botorch library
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

        # Scale output training data
        self.scalers = self.scale_output()

        # Transform best high-fidelity objective value
        self.parameter.acquisition_hyperparameters.best_f = float(self.scalers[1].transform(
            np.array([[self.parameter.acquisition_hyperparameters.best_f]])
        ))

        # Specify single design and corresponding dimensionality for regressor
        design = self.data[0].design
        self.dimensionality = len(design.input_space)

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

        # Sample test points
        # if self.dimensionality == 1:
        #     test_x = torch.linspace(0, 1, 50)[:, None]
        # else:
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
                observed_pred_lf = surrogate_lf.predict(test_x)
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

        # acq_test_lf = torch.tensor([acquisition(X=torch.tensor([[[x]]]), fid=0)
        #                             for x in test_x])
        # acq_test_hf = torch.tensor([acquisition(X=torch.tensor([[[x]]]), fid=1)
        #                             for x in test_x])

        # x = torch.cat([acq_test_lf[None, :], acq_test_hf[None, :]])

        # plt.figure()
        # plt.plot(test_x, acq_test_lf, 'b.', label='lf')
        # plt.plot(test_x, acq_test_hf, 'r.', label='hf')
        # plt.legend()
        # plt.tight_layout()

        if self.parameter.visualize_gp:
            # Plotting the optimization progress
            plot_mf_acq(
                test_x=test_x,
                observed_pred_hf=observed_pred_hf,
                observed_pred_lf=observed_pred_lf,
                data=self.data,
                scaler=self.scaler,
                acquisition=acquisition,
            )

        # Optimize the multi-fidelity acquisition and return new values
        new_x, cost, fid = optimize_multifidelity_acquisition(
            multifidelity_acq_f=acquisition,
            multifidelity_function=multifidelity_function,
            dimensionality=self.dimensionality,
        )
        # logging.info(
        #     "new_x (scaled) after optimize_multifidelity_acquisition %s at fidelity %s" % (str(
        #         new_x), str(fid))
        # )

        # Calculate candidate objective (potentially expensive)
        fun_eval = multifidelity_function.fidelity_functions[fid]
        lower, upper = fun_eval.scale_bounds.T
        new_x_unscaled = new_x * (upper - lower) + lower
        # logging.info(
        #     "new_x_unscaled for objective evaluation %s" % str(new_x_unscaled)
        # )

        new_obj = fun_eval(new_x_unscaled)

        # while bool(new_obj == 0.):
        #     logging.error("No output found. Rerunning...")
        #     new_x = np.random.rand(*new_x.shape)
        #     # Unscale unit cube random design
        #     new_x = new_x * (upper - lower) + lower
        #     new_obj = fun_eval(new_x)

        # # Scale input recommendation to unit cube
        # new_x = (new_x - lower) / (upper - lower)

        return new_x, new_obj, cost, fid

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
