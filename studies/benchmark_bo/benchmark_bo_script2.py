import math
import logging
import os
import shutil
import socket
import time
from typing import Any
import SALib
import gpytorch
from matplotlib import pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import f3dasm
import numpy as np
import mfb
from mfb.functions import FixedCoordinateBaseFun
import seaborn as sns


def sensitivity_analysis_helper(
    data_dimensionality,
    data_initial_doe_list,
    data_bounds,
    data_functions,
    data_seed,
    data_sampling_class,
    data_reduction,
    data_compute_outputs,
    data_dimensionality_reduced,
):

    data_initial_doe_list_reduced = []
    data_functions_reduced = []

    for data_fidelity, (data_initial_doe, data_function) in enumerate(zip(data_initial_doe_list, data_functions)):

        try:
            train_x = data_initial_doe.get_input_data().values
            train_y = data_initial_doe.get_output_data().values
        except:
            train_x = data_initial_doe.input.values
            train_y = data_initial_doe.output.values

        sp = SALib.ProblemSpec({
            'names': ['$x_%d$' % i for i in range(data_dimensionality)],
            'bounds': data_bounds,
            'outputs': ['y']
        })

        sp.set_samples(train_x)
        sp.set_results(train_y.flatten())

        sp.analyze_sobol(calc_second_order=False)
        # print(sp)

        if hasattr(data_function, 'base_fun'):
            if hasattr(data_function.base_fun, 'S1'):
                S1_analytical = data_function.base_fun.S1
                ST_analytical = data_function.base_fun.ST

                S1AE = np.mean(np.abs(S1_analytical - sp.analysis['S1']))
                STAE = np.mean(np.abs(ST_analytical - sp.analysis['ST']))

                # logging.info('S1 average error = %.3f' % S1AE)
                # logging.info('ST average error = %.3f' % STAE)

        # axes = sp.plot()
        # plt.tight_layout()

        if 'S1' in data_reduction:
            S_score_array = sp.analysis['S1']
        elif 'ST' in data_reduction:
            S_score_array = sp.analysis['ST']

        if 'min' in data_reduction:
            fixed_dimension_array = np.argsort(
                S_score_array)[:data_dimensionality_reduced]

            to_be_fixed_dimension_array = np.arange(data_dimensionality)[
                :data_dimensionality_reduced]

            if data_fidelity == 1 and data_functions[0].get_name() == 'SobolGstar' and len(
                [i for i in to_be_fixed_dimension_array if i not in fixed_dimension_array]
            ) != 0:
                logging.error(
                    'Misidentification of dimensions to be removed: fixed %s instead of %s' % (
                        fixed_dimension_array, to_be_fixed_dimension_array)
                )

        elif 'max' in data_reduction:
            fixed_dimension_array = np.argsort(
                S_score_array)[-data_dimensionality_reduced:]

        fixed_coordinate_array = train_x[np.argmin(
            train_y)][fixed_dimension_array]

        # logging.info('Data reduction = %s, fixed dimension = %d, fixed coordinate = %.4f' % (
        #     data_reduction, fixed_dimension, fixed_coordinate))

        data_bounds_reduced = data_bounds[np.array(
            [i for i in range(len(data_bounds))
             if i not in fixed_dimension_array]
        )]

        data_function_reduced = FixedCoordinateBaseFun(
            base_fun=data_function,
            base_dimensionality=data_dimensionality,
            fixed_coordinate_array=fixed_coordinate_array,
            fixed_dimension_array=fixed_dimension_array,
            scale_bounds=data_bounds_reduced,
        )

        data_parameter_domain_reduced = f3dasm.make_nd_continuous_domain(
            bounds=data_bounds_reduced,
            dimensionality=data_dimensionality - data_dimensionality_reduced,
        )

        train_sampler_reduced = data_sampling_class(
            design=data_parameter_domain_reduced,
            seed=data_seed,
        )

        scaled_samples_reduced = train_sampler_reduced.get_samples(
            numsamples=len(data_initial_doe),
        )

        scaled_input_dimension_reduced = scaled_samples_reduced.get_input_data().values

        input_dimension_reduced = scaled_input_dimension_reduced * \
            (data_bounds_reduced[:, 1] - data_bounds_reduced[:, 0]
             ) + data_bounds_reduced[:, 0]

        if data_compute_outputs:
            output_dimension_reduced = data_function_reduced(
                input_dimension_reduced)

            design_reduced = f3dasm.make_nd_continuous_domain(
                bounds=data_bounds_reduced,
                dimensionality=data_dimensionality - data_dimensionality_reduced,
            )

            data_initial_doe_reduced = f3dasm.ExperimentData(
                design=design_reduced
            )

            data_initial_doe_reduced.add_numpy_arrays(
                input=input_dimension_reduced,
                output=output_dimension_reduced,
            )

            data_functions_reduced.append(data_function_reduced)
            data_initial_doe_list_reduced.append(data_initial_doe_reduced)

        else:
            scaled_input_dimension_fixed = np.insert(
                scaled_input_dimension_reduced,
                fixed_dimension_array,
                fixed_coordinate_array,
                axis=1
            )

            domain = f3dasm.make_nd_continuous_domain(
                bounds=data_bounds,
                dimensionality=data_dimensionality,
            )

            data_initial_doe_fixed = f3dasm.ExperimentData(
                design=domain
            )

            data_initial_doe_fixed.add_numpy_arrays(
                input=scaled_input_dimension_fixed,
            )

            data_functions_reduced.append(data_function)
            data_initial_doe_list_reduced.append(data_initial_doe_fixed)

            data_bounds_reduced = data_bounds

    return data_initial_doe_list_reduced, data_bounds_reduced, data_functions_reduced


def analytic_data_helper(
    design: f3dasm.Design,
    data_nested: bool = True,
    data_hf_corr: float = 1.,
):

    #######################
    # Parameters: level 1 #
    #######################

    # design
    data_seed = design.get('data_seed')
    data_fun_seed = design.get('data_fun_seed')
    data_initial_doe_size_hf = design.get('data_initial_doe_size_hf')
    data_initial_doe_size_lf = design.get('data_initial_doe_size_lf')
    data_target_corr = design.get('data_target_corr')
    data_sampling_type = design.get('data_sampling_type')
    data_lf_cost = design.get('data_lf_cost')
    data_reduction = design.get('data_reduction')
    data_dimensionality = int(design.get('data_dimensionality'))
    data_fun_name = design.get('data_fun_name')
    data_dimensionality_reduced = design.get('data_dimensionality_reduced')
    data_prescribed_sensitivity_target = design.get(
        'data_prescribed_sensitivity_target')

    data_fun_seed = 0 if math.isnan(data_fun_seed) else data_fun_seed
    data_initial_doe_size_lf = 32 if math.isnan(
        data_initial_doe_size_lf) else int(data_initial_doe_size_lf)
    data_target_corr = .9 if math.isnan(data_target_corr) else data_target_corr
    data_lf_cost = .15 if math.isnan(data_lf_cost) else data_lf_cost
    data_dimensionality_reduced = 1 if math.isnan(
        data_dimensionality_reduced) else data_fun_seed
    data_prescribed_sensitivity_target = .01 if math.isnan(
        data_prescribed_sensitivity_target) else data_prescribed_sensitivity_target
    data_reduction = 'no_reduction' if math.isnan(
        data_reduction) else data_reduction

    # meta
    data_V_target = .05
    if data_dimensionality == 1:
        data_sampling_type = 'Sobol'

    #######################
    # Parameters: level 2 #
    #######################

    # meta
    data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))

    # derivative
    if data_sampling_type == 'Sobol':
        data_sampling_class = mfb.sampling.SobolSequence_torch
    elif data_sampling_type == 'Saltelli':
        data_sampling_class = mfb.sampling.SaltelliSequence_torch

    if data_fun_name == 'SobolGstar':
        # data_V_rest_target = ((1 + data_V_target) / (np.prod(1 + data_V_target * data_prescribed_sensitivity_target))
        data_V_rest_target = ((1 + data_V_target) / ((1 + data_V_target * data_prescribed_sensitivity_target) ** data_dimensionality_reduced)
                              ) ** (1 / (data_dimensionality - data_dimensionality_reduced)) - 1

        data_Vi_target = np.array(
            [data_V_target * data_prescribed_sensitivity_target] * data_dimensionality_reduced +
            [data_V_rest_target] * (data_dimensionality -
                                    data_dimensionality_reduced)
        )

    #######################
    # Parameters: level 3 #
    #######################

    # derivative
    data_fun_class = mfb.functions.find_function(query=data_fun_name)
    data_fun = data_fun_class(
        dimensionality=data_dimensionality,
        scale_bounds=data_bounds,
        offset=False,
        seed=data_fun_seed,
    )
    if data_fun_name == 'SobolGstar':
        data_fun.set_Vi_target(data_Vi_target)

    data_parameter_domain = f3dasm.make_nd_continuous_domain(
        bounds=data_bounds,
        dimensionality=data_dimensionality,
    )

    #######################
    # Parameters: level 4 #
    #######################

    # derivative
    data_functions = []

    for target_corr in [data_target_corr, data_hf_corr]:
        noise_augmentor = mfb.functions.NoiseInterpolator(
            noise_var=np.sqrt(1 / target_corr ** 2 - 1)
        )
        data_function = mfb.functions.NoisyBaseFun(
            seed=data_seed,
            base_fun=data_fun,
            dimensionality=data_dimensionality,
            noise_augmentor=noise_augmentor,
        )
        data_functions.append(data_function)

    data_initial_doe_list = []
    for fidelity, (fidelity_function, numsamples) in enumerate(
        zip(
            data_functions,
            [data_initial_doe_size_lf, data_initial_doe_size_hf]
        )
    ):
        if fidelity == 0 and not data_nested:
            sampler = data_sampling_class(
                design=data_parameter_domain, seed=data_seed + 1
            )
        else:
            sampler = data_sampling_class(
                design=data_parameter_domain, seed=data_seed
            )

        samples = sampler.get_samples(numsamples=numsamples)
        samples_output = fidelity_function(samples.get_input_data())
        samples.add_output(output=samples_output)

        data_initial_doe_list.append(samples)

    return data_dimensionality, data_initial_doe_list, data_bounds, data_functions, data_lf_cost, data_seed, data_sampling_class, data_reduction, data_dimensionality_reduced


def regression_helper(
    design: f3dasm.Design,
    regression_verbose_training: bool = False,
):

    #######################
    # Parameters: level 1 #
    #######################

    # design
    regression_seed = design.get('regression_seed')
    regression_type = design.get('regression_type')
    regression_covar_base_name = design.get('regression_covar_base_name')
    regression_mll_restarts = design.get('regression_mll_restarts')
    # regression_gp_initialization = design.get('regression_gp_initialization')

    # meta
    regression_training_iter = 100
    regression_opt_kwargs = dict(lr=0.1)
    regression_opt_class = torch.optim.Adam
    regression_likelihood_class = gpytorch.likelihoods.GaussianLikelihood
    regression_mean_base_class = gpytorch.means.ZeroMean
    regression_kernel_ard_num_dims = 1

    #######################
    # Parameters: level 2 #
    #######################

    # meta
    torch.manual_seed(seed=regression_seed)

    # derivative
    if regression_covar_base_name == 'adaptive':
        regression_covar_base_class = mfb.machinelearning.MaternKernel
    else:
        regression_covar_base_class = getattr(
            gpytorch.kernels, regression_covar_base_name
        )
    regression_parameters_class = getattr(
        mfb.machinelearning.gpr, regression_type + '_Parameters'
    )
    regression_class = getattr(mfb.machinelearning.gpr, regression_type)

    #######################
    # Parameters: level 3 #
    #######################

    if regression_type in ["Cokgj", "Cokgd"]:
        # Note: no fidelity mixture
        regression_mean = torch.nn.ModuleList([
            regression_mean_base_class(),
            regression_mean_base_class(),
        ])
        # Note: no fidelity mixture
        regression_covar = torch.nn.ModuleList([
            gpytorch.kernels.ScaleKernel(regression_covar_base_class(
                ard_num_dims=regression_kernel_ard_num_dims)),
            gpytorch.kernels.ScaleKernel(regression_covar_base_class(
                ard_num_dims=regression_kernel_ard_num_dims)),
        ])
    else:
        regression_mean = regression_mean_base_class()
        regression_covar = gpytorch.kernels.ScaleKernel(
            regression_covar_base_class(
                ard_num_dims=regression_kernel_ard_num_dims)
        )

    #######################
    # Parameters: level 4 #
    #######################

    # derivative
    regression_parameters = regression_parameters_class(
        likelihood=regression_likelihood_class(),
        kernel=regression_covar,
        mean=regression_mean,
        opt_algo=regression_opt_class,
        opt_algo_kwargs=regression_opt_kwargs,
        training_iter=regression_training_iter,
        mll_restarts=regression_mll_restarts,
        verbose_training=regression_verbose_training,
    )

    # return regression_type, regression_class, regression_parameters, regression_gp_initialization
    return regression_type, regression_class, regression_parameters, regression_covar_base_name == 'adaptive'


def optimization_helper(
    design: f3dasm.Design,
    regression_type: str,
    regression_class: Any,
    regression_parameters: Any,
    regression_gp_initialization: bool,
    regression_verbose_gpi: bool = False,
    optimization_verbose_acquisition: bool = False,
    optimization_verbose_outer_loop: bool = True,
    plot_mll: bool = False,
):

    #######################
    # Parameters: level 1 #
    #######################

    # design
    optimization_acquisition_type = design.get('optimization_acquisition_type')
    # optimization_hyperparameter_selection = design.get(
    #     'optimization_hyperparameter_selection')
    optimization_acquisition_beta = design.get('optimization_acquisition_beta')
    optimization_iterations = design.get('optimization_iterations')
    optimization_budget = int(design.get('optimization_budget'))
    # optimization_input_distance_threshold_lf = design.get(
    #     'optimization_input_distance_threshold_lf')
    # optimization_input_distance_threshold = design.get(
    #     'optimization_input_distance_threshold')
    # optimization_input_distance_threshold_end_lf = design.get(
    #     'optimization_input_distance_threshold_end_lf')
    # optimization_input_distance_threshold_end = design.get(
    #     'optimization_input_distance_threshold_end')
    optimization_acq_optimizer_type = design.get(
        'optimization_acq_optimizer_type')
    optimization_acq_restarts = design.get(
        'optimization_acq_restarts')
    optimization_acq_fidelity_terms = design.get(
        'optimization_acq_fidelity_terms')
    # optimization_fidelity_selection_control = design.get(
    #     'optimization_fidelity_selection_control')
    # optimization_fidelity_selection_adaptive = design.get(
    #     'optimization_fidelity_selection_adaptive')
    optimization_gpi_r2_threshold = design.get(
        'optimization_gpi_r2_threshold')
    optimization_gpi_n_check_factor = design.get(
        'optimization_gpi_n_check_factor')
    optimization_input_distance_threshold_programming = design.get(
        'optimization_input_distance_threshold_programming')
    optimization_fidelity_selection_control_type = design.get(
        'optimization_fidelity_selection_control_type')

    optimization_acq_fidelity_terms = 'no_terms' if optimization_acq_fidelity_terms != optimization_acq_fidelity_terms else optimization_acq_fidelity_terms
    optimization_iterations = 1 if math.isnan(optimization_iterations) else int(
        optimization_iterations)
    # optimization_input_distance_threshold_programming = 'explore_to_exploit_adaptive' if math.isnan(
    #     optimization_input_distance_threshold_programming) else optimization_input_distance_threshold_programming
    # optimization_fidelity_selection_control_type = 'standard' if math.isnan(
    #     optimization_fidelity_selection_control_type) else optimization_fidelity_selection_control_type
    optimization_gpi_r2_threshold = - \
        1e6 if math.isnan(
            optimization_gpi_r2_threshold) else optimization_gpi_r2_threshold
    optimization_gpi_n_check_factor = 1.5 if math.isnan(
        optimization_gpi_n_check_factor) else optimization_gpi_n_check_factor

    if math.isnan(optimization_acquisition_beta):
        if optimization_acquisition_type == 'UCB':
            optimization_acquisition_beta = 2.
        else:
            optimization_acquisition_beta = 0.

    # meta
    optimization_acq_opt_iterations = 100
    optimization_maximize = False
    optimization_hyperparameter_selection = 'fixed'
    optimization_input_distance_threshold = 'no_threshold'
    optimization_input_distance_threshold_lf = 'no_threshold'
    optimization_input_distance_threshold_end = 'fixed_threshold'
    optimization_input_distance_threshold_end_lf = 'fixed_threshold'
    optimization_fidelity_selection_control = False
    optimization_fidelity_selection_adaptive = False

    #######################
    # Parameters: level 2 #
    #######################

    # derivative
    if 'random' in optimization_acquisition_type:
        optimization_hyperparameter_selection = 'random'
    elif 'multinomial' in optimization_acquisition_type:
        optimization_hyperparameter_selection = 'multinomial'

    if optimization_acquisition_type == 'LogExpectedImprovement':
        acquisition_log = True
        optimization_acquisition_type = 'ExpectedImprovement'
    elif optimization_acquisition_type == 'LogProbabilityOfImprovement':
        acquisition_log = True
        optimization_acquisition_type = 'ProbabilityOfImprovement'
    else:
        acquisition_log = False

    if regression_type == 'Sogpr':
        best_f = -np.inf if optimization_maximize else np.inf
    else:
        best_f = [-np.inf if optimization_maximize else np.inf] * 2

    optimization_acquisition_parameters = mfb.optimization.Acquisition_Parameters(
        best_f=best_f,
        maximize=optimization_maximize,
        beta=optimization_acquisition_beta,
        optimizer_type=optimization_acq_optimizer_type,
        acq_restarts=optimization_acq_restarts,
        log=acquisition_log,
        verbose_acquisition=optimization_verbose_acquisition,
        fidelity_terms=optimization_acq_fidelity_terms,
    )

    if optimization_acquisition_type == 'MeanStdAcqCombination':
        optimization_acquisition_parameters.base_acq_class = mfb.machinelearning.acquisition_functions.ExpectedImprovement

    if 'adaptive' in optimization_acquisition_type:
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

        optimization_acquisition_class = getattr(
            mfb.machinelearning.acquisition_functions, 'VF' + optimization_acquisition_type
        )
        optimization_parameters_class = mfb.optimization.MFBayesianOptimizationTorch_Parameters
        optimizer_class = mfb.optimization.MFBayesianOptimizationTorch

    if optimization_input_distance_threshold_programming == optimization_input_distance_threshold_programming:
        if 'explore_to_exploit' in optimization_input_distance_threshold_programming:
            optimization_input_distance_threshold = 0.25
            optimization_input_distance_threshold_lf = 0.25
            if 'adaptive' in optimization_input_distance_threshold_programming:
                optimization_input_distance_threshold_end = 'adaptive_threshold'
                optimization_input_distance_threshold_end_lf = 'adaptive_threshold'
            elif 'linear' in optimization_input_distance_threshold_programming:
                optimization_input_distance_threshold_end = .15
                optimization_input_distance_threshold_end_lf = .15
        elif optimization_input_distance_threshold_programming == 'constant':
            optimization_input_distance_threshold = 0.25
            optimization_input_distance_threshold_lf = 0.25

    if optimization_fidelity_selection_control_type == optimization_fidelity_selection_control_type:
        if optimization_fidelity_selection_control_type == 'random':
            optimization_fidelity_selection_control = True
            optimization_fidelity_selection_adaptive = False
        elif optimization_fidelity_selection_control_type == 'adaptive':
            optimization_fidelity_selection_control = False
            optimization_fidelity_selection_adaptive = True

    #######################
    # Parameters: level 3 #
    #######################

    # derivative
    if regression_type == 'Sogpr':
        optimization_parameters = optimization_parameters_class(
            regressor=regression_class,
            regressor_hyperparameters=regression_parameters,
            gp_initialization=regression_gp_initialization,
            acquisition=optimization_acquisition_class,
            acquisition_hyperparameters=optimization_acquisition_parameters,
            hyperparameter_selection=optimization_hyperparameter_selection,
            input_distance_threshold=optimization_input_distance_threshold,
            input_distance_threshold_end=optimization_input_distance_threshold_end,
            acq_opt_iterations=optimization_acq_opt_iterations,
            r2_threshold=optimization_gpi_r2_threshold,
            n_check_factor=optimization_gpi_n_check_factor,
            plot_mll=plot_mll,
            # visualize_iteration=visualize_iteration,
            verbose_outer_loop=optimization_verbose_outer_loop,
            verbose_gpi=regression_verbose_gpi,
        )
    else:
        optimization_parameters = optimization_parameters_class(
            regressor=regression_class,
            regressor_hyperparameters=regression_parameters,
            gp_initialization=regression_gp_initialization,
            acquisition=optimization_acquisition_class,
            acquisition_hyperparameters=optimization_acquisition_parameters,
            hyperparameter_selection=optimization_hyperparameter_selection,
            input_distance_threshold_lf=optimization_input_distance_threshold_lf,
            input_distance_threshold=optimization_input_distance_threshold,
            input_distance_threshold_end_lf=optimization_input_distance_threshold_end_lf,
            input_distance_threshold_end=optimization_input_distance_threshold_end,
            acq_opt_iterations=optimization_acq_opt_iterations,
            fidelity_selection_control=optimization_fidelity_selection_control,
            fidelity_selection_adaptive=optimization_fidelity_selection_adaptive,
            # visualize_iteration=visualize_iteration,
            verbose_outer_loop=optimization_verbose_outer_loop,
        )

    #######################
    # Parameters: level 6 #
    #######################

    # derivative
    optimizer = optimizer_class(
        data=None,  # Data set later
        hyperparameters=optimization_parameters.__dict__,
    )

    return optimizer, optimization_iterations, optimization_budget


def benchmark_bo_function(
    design: f3dasm.Design,
    data_prescribed: bool = False,
    data_nested: bool = True,
    data_dimensionality_prescribed=None,
    data_initial_doe_list_prescribed: list = [],
    data_functions_prescribed=None,
    data_lf_cost_prescribed=None,
    data_seed_prescribed=None,
    data_sampling_class_prescribed=None,
    data_reduction_prescribed=None,
    data_initial_visualization=False,
    data_input_pair_visualization=False,
    data_dimensionality_reduced_prescribed=None,
    data_hf_corr=1.,
    # visualize_iteration: bool = False,
    regression_verbose_training: bool = False,
    regression_verbose_gpi: bool = False,
    optimize: bool = True,
    optimization_verbose_acquisition: bool = False,
    optimization_verbose_outer_loop: bool = False,
    plot_mll: bool = False,
):

    if not data_prescribed:
        (
            data_dimensionality,
            data_initial_doe_list,
            data_bounds,
            data_functions,
            data_lf_cost,
            data_seed,
            data_sampling_class,
            data_reduction,
            data_dimensionality_reduced,
        ) = analytic_data_helper(
            design=design,
            data_nested=data_nested,
            data_hf_corr=data_hf_corr,
        )
    else:
        data_dimensionality = data_dimensionality_prescribed
        data_initial_doe_list = data_initial_doe_list_prescribed
        data_bounds = data_bounds_prescribed
        data_functions = data_functions_prescribed
        data_lf_cost = data_lf_cost_prescribed
        data_seed = data_seed_prescribed
        data_sampling_class = data_sampling_class_prescribed
        data_reduction = data_reduction_prescribed
        data_dimensionality_reduced = data_dimensionality_reduced_prescribed

    if data_reduction != 'no_reduction' and data_dimensionality > 1:
        data_initial_doe_list, data_bounds, data_functions = sensitivity_analysis_helper(
            data_dimensionality=data_dimensionality,
            data_initial_doe_list=data_initial_doe_list,
            data_bounds=data_bounds,
            data_functions=data_functions,
            data_seed=data_seed,
            data_sampling_class=data_sampling_class,
            data_reduction=data_reduction,
            data_compute_outputs=not data_prescribed,
            data_dimensionality_reduced=data_dimensionality_reduced,
        )

    for fidelity, (data_function, data_initial_doe) in enumerate(zip(data_functions, data_initial_doe_list)):
        if np.isnan(data_initial_doe.get_output_data().values).any():
            optimize = False
            data_initial_doe.get_input_data().to_csv(
                '/home/leoguo/GitHub/MFB/studies/_datasets/input_only/%s_fid%d_to_be_evaluated.csv' % (
                    data_function.get_name(), fidelity
                )
            )

    regression_type, regression_class, regression_parameters, regression_gp_initialization = regression_helper(
        design=design,
        regression_verbose_training=regression_verbose_training,
    )

    if data_initial_visualization:

        xlabels = [f'$x_{d + 1}$' for d in range(data_dimensionality)]

        data_df = data_initial_doe.data.data

        g = sns.pairplot(
            data_df,
            x_vars=data_df.columns[:-1],
            y_vars=data_df.columns[-1:],
        )

        for i, (ax, lbl) in enumerate(zip(g.axes.flatten(), xlabels)):
            if i == 0:
                ax.set_ylabel('Objective')
            ax.set_xlabel(f'{lbl}')

        g.tight_layout()

    if data_input_pair_visualization:

        data_df = data_initial_doe.data.data

        g1 = sns.PairGrid(
            data_df,
            x_vars=data_df.columns[:-1],
            y_vars=data_df.columns[:-1],
            hue=('output', 'y'),
            palette='viridis',
            corner=True,
        )
        g1.map_lower(sns.scatterplot)
        # g.map_lower(sns.kdeplot, hue=None, levels=5, color=".2")
        g1.map_diag(sns.histplot, bins=20)

        # g1.axes[0, 0].remove()
        # g1.axes[1, 1].remove()

        g1.tight_layout()

    if regression_type == "Sogpr":
        data_function = data_functions[1]
        data_initial_doe = data_initial_doe_list[1]
    else:
        data_function = mfb.functions.MultiFidelityFunction(
            fidelity_functions=data_functions,
            # fidelity_parameters=[data_target_corr, 1.],
            costs=[data_lf_cost, 1.],
        )
        data_initial_doe = data_initial_doe_list

    optimizer, optimization_iterations, optimization_budget = optimization_helper(
        design=design,
        regression_class=regression_class,
        regression_type=regression_type,
        regression_parameters=regression_parameters,
        regression_gp_initialization=regression_gp_initialization,
        regression_verbose_gpi=regression_verbose_gpi,
        optimization_verbose_acquisition=optimization_verbose_acquisition,
        optimization_verbose_outer_loop=optimization_verbose_outer_loop,
        plot_mll=plot_mll,
    )

    if optimize:

        start = time.time()

        optimization_result = mfb.run_optimization_with_doe(
            samples_bounds=data_bounds,
            samples=data_initial_doe,
            optimizer=optimizer,
            function=data_function,
            iterations=optimization_iterations,
            budget=optimization_budget,
            jobnumber=design.job_number,
        )

        end = time.time()

        design.set('opt_time', end - start)

        logging.info('job %d optimal design = %s, optimal objective = %s' %
                     (design.job_number, optimization_result['x_rec'], optimization_result['y_rec']))
        # design.set('x_rec', optimization_result['x_rec'])
        design.set('y_rec', optimization_result['y_rec'])

    else:
        logging.info(
            'Optimization has not been started. Evaluation of missing objective values might be needed.'
        )

    return design


if __name__ == "__main__":
    pass
    # import warnings
    # warnings.filterwarnings(
    #     "ignore", message=".*jitter")
    # warnings.filterwarnings(
    #     "ignore", message=".*variance")

    if socket.gethostname() == 'hp':
        if os.path.exists('optimization_histories'):
            shutil.rmtree('optimization_histories')

        if os.path.exists('acquisition_histories'):
            shutil.rmtree('acquisition_histories')

        if os.path.exists('r2_histories'):
            shutil.rmtree('r2_histories')

    design = f3dasm.Design(
        dict_input={
            'data_dimensionality': 1,
            'data_fun_name': 'AlpineN2',
            'data_initial_doe_size_hf': 32,
            'data_sampling_type': 'Sobol',
            'data_seed': 0,

            'data_fun_seed': None,
            'data_initial_doe_size_lf': None,
            'data_target_corr': None,
            'data_lf_cost': None,
            'data_dimensionality_reduced': None,
            'data_prescribed_sensitivity_target': None,
            'data_reduction': None,

            # 'data_fun_seed': 0,
            # 'data_initial_doe_size_lf': 32,
            # 'data_target_corr': .9,
            # 'data_lf_cost': 0.15,
            # 'data_dimensionality_reduced': 1,
            # 'data_prescribed_sensitivity_target': .01,
            # 'data_reduction': 'no_reduction',
            # 'data_reduction': 'STmin',

            'regression_seed': 0,
            'regression_type': 'MultitaskGPR',
            'regression_covar_base_name': 'MaternKernel',
            'regression_mll_restarts': 1,
            # 'regression_gp_initialization': 0,

            'optimization_acquisition_type': 'LogExpectedImprovement',
            'optimization_budget': 1,
            'optimization_acq_optimizer_type': 'Adam',
            'optimization_acq_restarts': 1,

            'optimization_acquisition_beta': 0.,
            # 'optimization_acq_fidelity_terms': None,
            # 'optimization_iterations': 10,
            # 'optimization_input_distance_threshold_programming': 'explore_to_exploit_adaptive',
            # 'optimization_fidelity_selection_control_type': None,
            # 'optimization_gpi_r2_threshold': -1e6,
            # 'optimization_gpi_n_check_factor': 1.5,

            'optimization_acquisition_beta': None,
            'optimization_acq_fidelity_terms': None,
            'optimization_iterations': None,
            'optimization_input_distance_threshold_programming': None,
            'optimization_fidelity_selection_control_type': None,
            'optimization_gpi_r2_threshold': None,
            'optimization_gpi_n_check_factor': None,

            # optimization_acquisition_type values: standard acqs, adaptive (cannot be combined with fixed hps)
            # 'optimization_acquisition_type': 'UpperConfidenceBound',
            # 'optimization_acquisition_type': 'ExpectedImprovement',
            # 'optimization_acquisition_type': 'ProbabilityOfImprovement',
            # 'optimization_acquisition_type': 'LogExpectedImprovement',
            # 'optimization_acquisition_type': 'LogProbabilityOfImprovement',
            # 'optimization_acquisition_type': 'ThompsonSampling',
            # 'optimization_acquisition_type': 'adaptive',
            # 'optimization_acquisition_type': 'adaptive_multinomial',
            # 'optimization_acq_fidelity_terms': 'CR',
            # 'optimization_acq_fidelity_terms': 'CR_corr',
            # optimization_hyperparameter_selection values: fixed (cannot be combined with adaptive acq), multinomial, random, scheduling
            # 'optimization_hyperparameter_selection': 'multinomial',
            # 'optimization_hyperparameter_selection': 'random',
            # 'optimization_hyperparameter_selection': 'fixed',
            # 'optimization_input_distance_threshold_programming': 'constant',
            # 'optimization_input_distance_threshold_programming': 'explore_to_exploit_linear',
            # 'optimization_input_distance_threshold_lf': 'no_threshold',
            # 'optimization_input_distance_threshold_lf': .15,
            # 'optimization_input_distance_threshold_end_lf': 'adaptive_threshold',
            # 'optimization_input_distance_threshold': 'no_threshold',
            # 'optimization_input_distance_threshold': .25,
            # 'optimization_input_distance_threshold_end': 'adaptive_threshold',
            # 'optimization_fidelity_selection_control_type': 'adaptive',
            # 'optimization_fidelity_selection_control_type': 'random',
            # 'optimization_fidelity_selection_control': False,
            # 'optimization_fidelity_selection_adaptive': False,
        },
        dict_output={
            'y_rec': np.nan,
        },
        jobnumber=0
    )

    ###########################
    # Prescribed data section #
    ###########################

    path_lf = '/home/leoguo/GitHub/MFB/studies/_datasets/3D/SobolGstar_seed0_1.0corr_N640.csv'
    path_hf = '/home/leoguo/GitHub/MFB/studies/_datasets/3D/SobolGstar_seed0_1.0corr_N640.csv'
    data_initial_prescribed_df_list = [
        pd.read_csv(path_lf, header=[0, 1], index_col=0),
        pd.read_csv(path_hf, header=[0, 1], index_col=0),
    ]

    data_dimensionality_prescribed = 3
    data_dimensionality_reduced_prescribed = 1
    data_bounds_prescribed = np.tile(
        [0.0, 1.0], (data_dimensionality_prescribed, 1)
    )

    prescribed_domain = f3dasm.make_nd_continuous_domain(
        bounds=data_bounds_prescribed, dimensionality=data_dimensionality_prescribed)

    base_fun_prescribed = mfb.functions.pybenchfunction.SobolGstar(
        dimensionality=data_dimensionality_prescribed,
        scale_bounds=data_bounds_prescribed,
        offset=False,
    )

    data_functions_prescribed = [
        base_fun_prescribed,
        base_fun_prescribed,
    ]

    data_initial_doe_list_prescribed = []
    for data_initial_prescribed_df in data_initial_prescribed_df_list:
        prescribed_doe = f3dasm.ExperimentData(design=prescribed_domain)
        prescribed_doe.add_numpy_arrays(
            input=data_initial_prescribed_df.input.values,
            output=data_initial_prescribed_df.output.values,
        )
        data_initial_doe_list_prescribed.append(prescribed_doe)

    data_lf_cost_prescribed = 0.2
    data_seed_prescribed = 0
    data_sampling_class_prescribed = mfb.sampling.SaltelliSequence_torch
    data_reduction_prescribed = None

    #############################
    # Running the main function #
    #############################

    design = benchmark_bo_function(
        design,
        data_prescribed=False,
        # data_nested=False,
        data_dimensionality_prescribed=data_dimensionality_prescribed,
        data_initial_doe_list_prescribed=data_initial_doe_list_prescribed,
        data_functions_prescribed=data_functions_prescribed,
        data_lf_cost_prescribed=data_lf_cost_prescribed,
        data_seed_prescribed=data_seed_prescribed,
        data_sampling_class_prescribed=data_sampling_class_prescribed,
        data_reduction_prescribed=data_reduction_prescribed,
        # data_initial_visualization=True,
        data_dimensionality_reduced_prescribed=data_dimensionality_reduced_prescribed,
        data_hf_corr=1.,
        # data_input_pair_visualization=True,
        # data_initial_regional=True,
        # regression_verbose_training=True,
        # regression_verbose_gpi=True,
        optimize=True,
        # optimization_verbose_acquisition=True,
        optimization_verbose_outer_loop=True,
        # visualize_iteration=True,
        # plot_mll=True,
    )
    logging.info(design.output_data)

    plt.show()
