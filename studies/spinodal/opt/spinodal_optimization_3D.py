import logging
import socket
import mfb
import gpytorch
import f3dasm
import numpy as np
import pandas as pd
import os
import torch
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'doe'))  # NOQA
from spinodal_script import spinodal_objective  # NOQA


def spinodal_opt_function(design: f3dasm.Design, hyperparameters: dict, pbs_jobid):

    data_initial_doe = pd.read_csv(
        str(Path(__file__).parent / 'data_combined_3D.csv'),
        header=[0, 1], index_col=0
    )

    data_initial_doe = data_initial_doe[data_initial_doe.output.EA != 'ERROR'].reset_index(
        drop=True)

    # design
    regression_type = design.get('regression_type')
    regression_covar_base_name = design.get('regression_covar_base_name')
    regression_gp_initialization = design.get('regression_gp_initialization')
    optimization_hyperparameter_selection = design.get(
        'optimization_hyperparameter_selection')
    optimization_acquisition_type = design.get('optimization_acquisition_type')
    optimization_input_distance_threshold = design.get(
        'optimization_input_distance_threshold')
    optimization_input_distance_threshold_end = design.get(
        'optimization_input_distance_threshold_end')
    optimization_input_distance_threshold_lf = design.get(
        'optimization_input_distance_threshold_lf')
    optimization_input_distance_threshold_end_lf = design.get(
        'optimization_input_distance_threshold_end_lf')

    # hyper
    data_dimensionality = hyperparameters.data.dimensionality
    data_fidelity_parameter_name = hyperparameters.data.fidelity_parameter_name
    data_low_fidelity_parameter = hyperparameters.data.low_fidelity_parameter
    data_high_fidelity_parameter = hyperparameters.data.high_fidelity_parameter
    regression_seed = hyperparameters.regression.seed
    # regression_gp_initialization = hyperparameters.regression.gp_initialization
    optimization_objective_name = hyperparameters.optimization.objective_name
    optimization_lf_cost = hyperparameters.optimization.lf_cost
    optimization_iterations = hyperparameters.optimization.iterations
    optimization_budget = hyperparameters.optimization.budget
    # optimization_hyperparameter_selection = hyperparameters.optimization.hyperparameter_selection
    # optimization_input_distance_threshold = hyperparameters.optimization.input_distance_threshold
    # optimization_input_distance_threshold_end = hyperparameters.optimization.input_distance_threshold_end
    # optimization_input_distance_threshold_lf = hyperparameters.optimization.input_distance_threshold_lf
    # optimization_input_distance_threshold_end_lf = hyperparameters.optimization.input_distance_threshold_end_lf

    result = spinodal_opt(
        data_initial_doe=data_initial_doe,
        data_dimensionality=data_dimensionality,
        data_fidelity_parameter_name=data_fidelity_parameter_name,
        data_low_fidelity_parameter=data_low_fidelity_parameter,
        data_high_fidelity_parameter=data_high_fidelity_parameter,
        regression_seed=regression_seed,
        regression_type=regression_type,
        regression_covar_base_name=regression_covar_base_name,
        regression_gp_initialization=regression_gp_initialization,
        optimization_acquisition_type=optimization_acquisition_type,
        optimization_lf_cost=optimization_lf_cost,
        optimization_iterations=optimization_iterations,
        optimization_budget=optimization_budget,
        optimization_objective_name=optimization_objective_name,
        optimization_hyperparameter_selection=optimization_hyperparameter_selection,
        optimization_input_distance_threshold=optimization_input_distance_threshold,
        optimization_input_distance_threshold_end=optimization_input_distance_threshold_end,
        optimization_input_distance_threshold_lf=optimization_input_distance_threshold_lf,
        optimization_input_distance_threshold_end_lf=optimization_input_distance_threshold_end_lf,
        jobnumber=design.job_number,
        pbs_jobid=pbs_jobid,
    )

    x_rec = result['x_rec'].flatten()
    y_rec = result['y_rec']

    # design.set('Ro_rec', x_rec[0])
    design.set('Theta_1_rec', x_rec[0])
    design.set('Theta_2_rec', x_rec[1])
    design.set('Theta_3_rec', x_rec[2])

    if optimization_objective_name == "EA":
        design.set('EA', y_rec)
    else:
        design.set('Peak_Force', y_rec)

    return design


def spinodal_opt(
        data_initial_doe,
        data_dimensionality,
        data_fidelity_parameter_name,
        data_low_fidelity_parameter,
        data_high_fidelity_parameter,
        regression_seed,
        regression_type,
        regression_covar_base_name,
        regression_gp_initialization,
        optimization_acquisition_type,
        optimization_lf_cost,
        optimization_iterations,
        optimization_budget,
        optimization_objective_name,
        optimization_hyperparameter_selection,
        optimization_input_distance_threshold,
        optimization_input_distance_threshold_end,
        optimization_input_distance_threshold_lf,
        optimization_input_distance_threshold_end_lf,
        jobnumber,
        pbs_jobid,
):

    #######################
    # Parameters: level 1 #
    #######################

    # Data-related
    # meta
    save_r2 = 1

    # Regression-related
    # meta
    regression_training_iter = 150
    regression_opt_kwargs = dict(lr=0.1)
    regression_opt_class = torch.optim.Adam
    regression_likelihood_class = gpytorch.likelihoods.GaussianLikelihood
    regression_mean_base_class = gpytorch.means.ZeroMean

    # Optimization-related
    # meta
    optimization_maximize = True

    #######################
    # Parameters: level 2 #
    #######################

    # Regression-related
    # derivative
    regression_covar_base_class = getattr(
        gpytorch.kernels, regression_covar_base_name
    )

    #######################
    # Parameters: level 3 #
    #######################

    # Regression-related
    # derivative
    torch.manual_seed(seed=regression_seed)

    regression_parameters_class = getattr(
        mfb.machinelearning.gpr, regression_type + '_Parameters'
    )
    regressor_class = getattr(mfb.machinelearning.gpr, regression_type)

    if regression_type in ["Cokgj", "Cokgd"]:
        # Note: no fidelity mixture
        regression_mean = torch.nn.ModuleList([
            regression_mean_base_class(),
            regression_mean_base_class(),
        ])
        # Note: no fidelity mixture
        regression_covar = torch.nn.ModuleList([
            gpytorch.kernels.ScaleKernel(regression_covar_base_class()),
            gpytorch.kernels.ScaleKernel(regression_covar_base_class()),
        ])
    else:
        regression_mean = regression_mean_base_class()
        regression_covar = gpytorch.kernels.ScaleKernel(
            regression_covar_base_class()
        )

    # Optimization-related
    # derivative
    if regression_type == 'Sogpr':
        best_f = -np.inf if optimization_maximize else np.inf
    else:
        best_f = [-np.inf if optimization_maximize else np.inf] * 2

    optimization_acquisition_parameters = mfb.optimization.Acquisition_Parameters(
        best_f=best_f,
        maximize=optimization_maximize,
        log=True,
    )

    if optimization_acquisition_type == 'adaptive':
        optimization_acquisition_type = 'UpperConfidenceBound'  # placeholder

    if regression_type == "Sogpr":
        optimization_iterations = optimization_budget
        optimization_budget = None

        optimization_acquisition_class = getattr(
            mfb.machinelearning.acquisition_functions, optimization_acquisition_type
        )
        optimization_parameters_class = mfb.optimization.BayesianOptimizationTorch_Parameters
        optimizer_class = mfb.optimization.BayesianOptimizationTorch
    else:
        # optimization_acquisition_class = mfb.machinelearning.acquisition_functions.VFUpperConfidenceBound
        # optimization_parameters_class = mfb.optimization.MFBayesianOptimizationTorch_Parameters
        # optimizer_class = mfb.optimization.MFBayesianOptimizationTorch

        # optimization_acquisition_type = 'VF' + optimization_acquisition_type
        # if optimization_acquisition_type == 'adaptive':
        #     optimization_acquisition_type = 'VFUpperConfidenceBound'  # placeholder

        optimization_acquisition_class = getattr(
            mfb.machinelearning.acquisition_functions, 'VF' + optimization_acquisition_type
        )
        optimization_parameters_class = mfb.optimization.MFBayesianOptimizationTorch_Parameters
        optimizer_class = mfb.optimization.MFBayesianOptimizationTorch

    #######################
    # Parameters: level 4 #
    #######################

    # Regression-related
    # derivative
    regression_parameters = regression_parameters_class(
        likelihood=regression_likelihood_class(),
        kernel=regression_covar,
        mean=regression_mean,
        opt_algo=regression_opt_class,
        opt_algo_kwargs=regression_opt_kwargs,
        training_iter=regression_training_iter,
    )

    # Optimization-related
    # derivative
    fidelity_functions = []

    for fidelity_parameter in [data_low_fidelity_parameter, data_high_fidelity_parameter]:
        # To be implemented accordingly
        if data_fidelity_parameter_name == "res":
            fidelity_function = SpinodalFunction(
                seed=123,
                res=fidelity_parameter,
                objective=optimization_objective_name,
                jobnumber=jobnumber,
                pbs_jobid=pbs_jobid,
            )
        bounds = fidelity_function.scale_bounds
        domain = f3dasm.make_nd_continuous_domain(
            bounds=bounds, dimensionality=data_dimensionality
        )
        fidelity_functions.append(fidelity_function)

    multifidelity_function = mfb.functions.MultiFidelityFunction(
        fidelity_functions=fidelity_functions,
        fidelity_parameters=[0., 1.],
        costs=[optimization_lf_cost, 1.],
    )

    if regression_type == "Sogpr":
        optimization_function = fidelity_functions[1]
    else:
        optimization_function = multifidelity_function

    optimization_fidelity_initial_does = []
    for fidelity_parameter in [data_low_fidelity_parameter, data_high_fidelity_parameter]:
        samples_fidelity = f3dasm.ExperimentData(design=domain)

        output_arr = data_initial_doe.output[
            data_initial_doe.input[data_fidelity_parameter_name] == fidelity_parameter
        ][optimization_objective_name].values[:, None].astype(float)
        output_arr = output_arr[:len(output_arr) // 2]

        input_arr = data_initial_doe.input[
            data_initial_doe.input[data_fidelity_parameter_name] == fidelity_parameter
        ].drop([data_fidelity_parameter_name, 'scale_factor', 'time_max', 'time_step'], axis=1).values
        input_arr = input_arr[:len(input_arr) // 2]

        if regression_type != "Sogpr" and fidelity_parameter == data_high_fidelity_parameter:
            samples_fidelity.add_numpy_arrays(
                input_arr[:len(output_arr) // 2], output_arr[:len(output_arr) // 2])
        else:
            samples_fidelity.add_numpy_arrays(input_arr, output_arr)

        optimization_fidelity_initial_does.append(samples_fidelity)

    if regression_type == "Sogpr":
        optimization_initial_doe = optimization_fidelity_initial_does[1]
    else:
        optimization_initial_doe = optimization_fidelity_initial_does

    #######################
    # Parameters: level 5 #
    #######################

    # Optimization-related
    # derivative
    if regression_type == 'Sogpr':
        optimization_parameters = optimization_parameters_class(
            regressor=regressor_class,
            acquisition=optimization_acquisition_class,
            regressor_hyperparameters=regression_parameters,
            acquisition_hyperparameters=optimization_acquisition_parameters,
            hyperparameter_selection=optimization_hyperparameter_selection,
            # bma=optimization_regression_bma,
            input_distance_threshold=optimization_input_distance_threshold,
            input_distance_threshold_end=optimization_input_distance_threshold_end,
            save_r2=save_r2,
            gp_initialization=regression_gp_initialization,
        )
    else:
        optimization_parameters = optimization_parameters_class(
            regressor=regressor_class,
            acquisition=optimization_acquisition_class,
            regressor_hyperparameters=regression_parameters,
            acquisition_hyperparameters=optimization_acquisition_parameters,
            hyperparameter_selection=optimization_hyperparameter_selection,
            # bma=optimization_regression_bma,
            input_distance_threshold_lf=optimization_input_distance_threshold_lf,
            input_distance_threshold=optimization_input_distance_threshold,
            input_distance_threshold_end_lf=optimization_input_distance_threshold_end_lf,
            input_distance_threshold_end=optimization_input_distance_threshold_end,
            save_r2=save_r2,
            gp_initialization=regression_gp_initialization,
        )

    #######################
    # Parameters: level 6 #
    #######################

    # Optimization-related
    # derivative
    optimizer = optimizer_class(
        data=None,  # Data set later
        hyperparameters=optimization_parameters.__dict__,
    )

    #######################
    # Optimization result #
    #######################

    optimization_result = mfb.run_optimization_with_doe(
        optimizer=optimizer,
        function=optimization_function,
        iterations=optimization_iterations,
        samples=optimization_initial_doe,
        samples_bounds=fidelity_function.scale_bounds,
        budget=optimization_budget,
        jobnumber=jobnumber,
    )

    return optimization_result


class SpinodalFunction(f3dasm.Function):
    def __init__(
            self,
            seed=None,
            res: float = 30.,
            time_step: float = 0.001,
            scale_factor: float = 1.,
            objective: str = 'EA',
            jobnumber: int = 0,
            pbs_jobid=0,
            iteration_number: int = 0,
    ):
        super().__init__(seed)
        self.res = res
        self.time_step = time_step
        self.scale_factor = scale_factor
        self.objective = objective
        self.jobnumber = jobnumber
        self.pbs_jobid = pbs_jobid
        self.iteration_number = iteration_number
        self.scale_bounds = np.array(
            [
                # [.3, .6],
                [0., 90],
                [0., 90],
                [0., 90],
            ]
        )

    def __call__(self, input_x: f3dasm.ExperimentData) -> np.ndarray:

        input_x[np.round(input_x, 2) == 90.] = 90. - 1e-2
        input_x[np.round(input_x, 2) == 0.] = 0. + 1e-2

        Objective = 0.
        while bool(Objective == 0.) or bool(Objective == 'ERROR'):
            input_x_fid = np.insert(input_x, 0, self.res)
            input_x_fid = np.insert(input_x_fid, 0, 0.3)

            output, _, work_directory, resources_directory = spinodal_objective(
                X=input_x_fid,
                time_step=self.time_step,
                scale_factor=self.scale_factor,
                jobnumber=self.jobnumber,
                iteration_number=self.iteration_number,
                pbs_jobid=self.pbs_jobid,
                return_wd=True,
            )

            if self.objective == 'EA':
                Objective = output[1]
            if self.objective == 'Peak_Force':
                Objective = output[2]

            if socket.gethostname() == 'hp':
                break

            if bool(Objective == 0.) or bool(Objective == 'ERROR'):
                logging.error('Null objective. Retrying with a random design.')

                shutil.rmtree(work_directory)
                shutil.copytree(src=resources_directory, dst=work_directory)

                input_x_scaled = np.random.rand(*input_x.shape)
                input_x = self.scale_bounds[:, 0] + input_x_scaled * \
                    (self.scale_bounds[:, 1] - self.scale_bounds[:, 0])

        return np.array([Objective])[:, None]
