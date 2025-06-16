import logging
import os
import shutil
import socket
import time
import SALib
import gpytorch
from matplotlib import pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import f3dasm
import numpy as np
import mfb


def benchmark_bo_function(
    design: f3dasm.Design,
    data_initial_regional: bool = False,
    visualize_iteration: bool = False,
    verbose_training: bool = False,
    verbose_acquisition: bool = False,
    optimization_initial_doe_prescribed=None,
    nested_data: bool = True,
    verbose_outer_loop: bool = False,
    data_Vi_target=None,
):

    #######################
    # Parameters: level 1 #
    #######################

    # Data-related
    # design
    data_seed = design.get('data_seed')
    data_aug_coeff = design.get('data_aug_coeff')
    data_hf_aug_coeff = design.get('data_hf_aug_coeff')
    data_dimensionality = int(design.get('data_dimensionality'))
    data_initial_doe_size_hf = design.get('data_initial_doe_size_hf')
    data_initial_doe_size_lf = design.get('data_initial_doe_size_lf')
    data_target_corr = design.get('data_target_corr')
    data_sampling_type = design.get('data_sampling_type')

    # meta
    data_analytic = True
    save_r2 = True

    # Regression-related
    # design
    regression_seed = design.get('regression_seed')
    regression_type = design.get('regression_type')
    regression_covar_base_name = design.get('regression_covar_base_name')
    regression_mll_restarts = design.get('regression_mll_restarts')
    regression_gp_initialization = design.get('regression_gp_initialization')

    # meta
    regression_training_iter = 100
    regression_opt_kwargs = dict(lr=0.1)
    regression_opt_class = torch.optim.Adam
    regression_likelihood_class = gpytorch.likelihoods.GaussianLikelihood
    regression_mean_base_class = gpytorch.means.ZeroMean
    regression_kernel_ard_num_dims = 1

    # Optimization-related
    # design
    optimization_acquisition_type = design.get('optimization_acquisition_type')
    optimization_lf_cost = design.get('optimization_lf_cost')
    # optimization_trial = design.get('optimization_trial')
    optimization_hyperparameter_selection = design.get(
        'optimization_hyperparameter_selection')
    # optimization_regression_bma = design.get('optimization_regression_bma')
    optimization_acquisition_beta = design.get('optimization_acquisition_beta')
    optimization_iterations = design.get('optimization_iterations')
    optimization_budget = design.get('optimization_budget')
    optimization_input_distance_threshold_lf = design.get(
        'optimization_input_distance_threshold_lf')
    optimization_input_distance_threshold = design.get(
        'optimization_input_distance_threshold')
    optimization_input_distance_threshold_end_lf = design.get(
        'optimization_input_distance_threshold_end_lf')
    optimization_input_distance_threshold_end = design.get(
        'optimization_input_distance_threshold_end')
    optimization_acq_optimizer_type = design.get(
        'optimization_acq_optimizer_type'
    )
    optimization_acq_restarts = design.get(
        'optimization_acq_restarts'
    )
    optimization_acq_fidelity_terms = design.get(
        'optimization_acq_fidelity_terms'
    )
    optimization_fidelity_selection_control = design.get(
        'optimization_fidelity_selection_control'
    )
    optimization_fidelity_selection_adaptive = design.get(
        'optimization_fidelity_selection_adaptive'
    )
    optimization_gpi_r2_threshold = design.get(
        'optimization_gpi_r2_threshold'
    )
    optimization_gpi_n_check_factor = design.get(
        'optimization_gpi_n_check_factor'
    )

    # meta
    optimization_acq_opt_iterations = 100
    optimization_maximize = False

    #######################
    # Parameters: level 2 #
    #######################

    # Data-related
    # derivative

    if data_analytic or optimization_initial_doe_prescribed is None:
        # design
        data_aug_type = design.get('data_aug_type')
        data_fun_name = design.get('data_fun_name')

        # meta
        data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))
        regional_data_bounds = np.tile([0.1, 0.3], (data_dimensionality, 1))
    else:
        # To be implemented accordingly
        data_dimensionality = optimization_initial_doe_prescribed[0].shape[-1] - 1
        data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))

    if data_sampling_type == 'Sobol':
        data_sampling_class = mfb.sampling.SobolSequence_torch
    elif data_sampling_type == 'Saltelli':
        data_sampling_class = mfb.sampling.SaltelliSequence_torch

    # Regression-related
    # derivative
    regression_covar_base_class = getattr(
        gpytorch.kernels, regression_covar_base_name
    )

    #######################
    # Parameters: level 3 #
    #######################

    # Data-related
    # derivative
    if data_analytic or optimization_initial_doe_prescribed is None:
        data_fun_class = mfb.functions.find_function(query=data_fun_name)
        data_fun = data_fun_class(
            dimensionality=data_dimensionality,
            scale_bounds=data_bounds,
            offset=False,
        )

        if data_fun_name == 'SobolGstar' and data_Vi_target is not None:
            data_fun.set_Vi_target(data_Vi_target)

        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=regional_data_bounds if data_initial_regional else data_bounds,
            dimensionality=data_dimensionality,
        )
    else:
        # To be implemented accordingly
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=data_bounds,
            dimensionality=data_dimensionality,
        )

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

    if optimization_acquisition_type == 'LogExpectedImprovement':
        acquisition_log = True
        optimization_acquisition_type = 'ExpectedImprovement'
    elif optimization_acquisition_type == 'LogProbabilityOfImprovement':
        acquisition_log = True
        optimization_acquisition_type = 'ProbabilityOfImprovement'
    else:
        acquisition_log = False

    # Optimization-related
    # derivative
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
        verbose_acquisition=verbose_acquisition,
        fidelity_terms=optimization_acq_fidelity_terms,
    )

    if optimization_acquisition_type == 'MeanStdAcqCombination':
        optimization_acquisition_parameters.base_acq_class = mfb.machinelearning.acquisition_functions.ExpectedImprovement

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
        mll_restarts=regression_mll_restarts,
        verbose_training=verbose_training,
    )

    # Optimization-related
    # derivative
    fidelity_functions = []

    for aug_coeff, target_corr in zip([data_aug_coeff, data_hf_aug_coeff], [data_target_corr, 1]):
        if data_analytic:
            if data_aug_type == 'noise':
                noise_augmentor = mfb.functions.NoiseInterpolator(
                    # noise_var=1., aug_coeff=aug_coeff,
                    noise_var=np.sqrt(1 / target_corr ** 2 - 1)
                )
                fidelity_function = mfb.functions.NoisyBaseFun(
                    seed=data_seed,
                    base_fun=data_fun,
                    dimensionality=data_dimensionality,
                    noise_augmentor=noise_augmentor,
                )
            else:
                scale_augmentor = mfb.functions.Scale(
                    scale_factor=mfb.functions.fidelity_augmentors.scale_factor, aug_coeff=aug_coeff,
                )
                fidelity_function = mfb.functions.BiasedBaseFun(
                    seed=data_seed,
                    base_fun=data_fun,
                    dimensionality=data_dimensionality,
                    scale_augmentor=scale_augmentor,
                )
        else:
            # To be implemented accordingly
            fidelity_function = None

        fidelity_functions.append(fidelity_function)

    multifidelity_function = mfb.functions.MultiFidelityFunction(
        fidelity_functions=fidelity_functions,
        fidelity_parameters=[data_aug_coeff, 1.],
        costs=[optimization_lf_cost, 1.],
    )

    if regression_type == "Sogpr":
        optimization_function = fidelity_functions[1]
    else:
        optimization_function = multifidelity_function

    optimization_fidelity_initial_does = []
    if data_analytic or optimization_initial_doe_prescribed is None:
        for fidelity, (fidelity_function, numsamples) in enumerate(
            zip(
                fidelity_functions,
                [data_initial_doe_size_lf, data_initial_doe_size_hf]
            )
        ):
            if fidelity == 0 and not nested_data:
                sampler = data_sampling_class(
                    design=data_parameter_domain, seed=data_seed + 1
                )
            else:
                sampler = data_sampling_class(
                    design=data_parameter_domain, seed=data_seed
                )
            if data_sampling_type == 'Saltelli':
                numsamples = max(data_dimensionality + 2, numsamples -
                                 numsamples % (data_dimensionality + 2))
            samples = sampler.get_samples(numsamples=numsamples)
            samples_output = fidelity_function(samples.get_input_data())
            samples.add_output(output=samples_output)

            optimization_fidelity_initial_does.append(samples)

            ########################
            # Sensitivity analysis #
            ########################

            train_x = samples.get_input_data().values
            train_y = samples.get_output_data().values

            sp = SALib.ProblemSpec({
                'names': ['$x_%d$' % i for i in range(data_dimensionality)],
                'bounds': data_bounds,
                'outputs': ['y']
            })

            sp.set_samples(train_x)
            sp.set_results(train_y.flatten())

            sp.analyze_sobol(calc_second_order=False)
            print(sp)

            if hasattr(fidelity_function.base_fun, 'S1'):
                S1_analytical = fidelity_function.base_fun.S1
                ST_analytical = fidelity_function.base_fun.ST

                S1AE = np.mean(np.abs(S1_analytical - sp.analysis['S1']))
                STAE = np.mean(np.abs(ST_analytical - sp.analysis['ST']))

                print('S1 average error', S1AE)
                print('ST average error', STAE)

            # axes = sp.plot()
            # plt.tight_layout()

            ##########################
            # Design space reduction #
            ##########################

            fixed_dimension = sp.analysis['S1'].argmax()
            fixed_coordinate = train_x[np.argmin(train_y)][fixed_dimension]

            bounds_reduced = data_bounds[range(
                len(data_bounds)) != fixed_dimension]

            data_parameter_domain_reduced = f3dasm.make_nd_continuous_domain(
                bounds=bounds_reduced,
                dimensionality=data_dimensionality - 1,
            )

            train_sampler_reduced = mfb.sampling.SaltelliSequence_torch(
                design=data_parameter_domain_reduced,
                seed=data_seed,
            )

            scaled_samples_reduced = train_sampler_reduced.get_samples(
                numgroups=numsamples)

            scaled_samples_reduced

            # def fidelity_function_reduced(
            #     x): return fidelity_function(np.insert(x, fixed_dimension, fixed_coordinate))

            # fidelity_function_reduced

    else:
        # To be implemented accordingly
        optimization_fidelity_initial_does = [
            f3dasm.ExperimentData(design=data_parameter_domain),
            f3dasm.ExperimentData(design=data_parameter_domain),
        ]

        # if regression_type != "Sogpr":
        #     optimization_initial_doe_prescribed[1] = optimization_initial_doe_prescribed[1][:len(
        #         optimization_initial_doe_prescribed[1]) // 2]

        for m in range(2):
            optimization_fidelity_initial_does[m].data.data = optimization_initial_doe_prescribed[m]

    if regression_type == "Sogpr":
        optimization_initial_doe = optimization_fidelity_initial_does[1]
    else:
        optimization_initial_doe = optimization_fidelity_initial_does

    #######################
    # Parameters: level 5 #
    #######################

    #####################
    # Regression result #
    #####################

    # Regression-related
    # derivative

    # if regression_type == "Sogpr":

    #     scaler = StandardScaler()
    #     pre_opt_data_scaled = f3dasm.ExperimentData(
    #         design=data_parameter_domain)
    #     pre_opt_data_scaled.add_numpy_arrays(
    #         input=optimization_initial_doe.get_input_data()
    #     )

    #     train_y = torch.tensor(
    #         optimization_initial_doe.get_output_data().values.flatten()
    #     )
    #     scaler.fit(train_y.numpy()[:, None])
    #     train_y_scaled = torch.tensor(
    #         scaler.transform(train_y.numpy()[:, None]).flatten())

    #     pre_opt_data_scaled.add_output(output=train_y_scaled)

    #     regressor = regressor_class(
    #         train_data=pre_opt_data_scaled,
    #         design=data_parameter_domain,
    #         parameter=regression_parameters,
    #     )

    #     surrogate = regressor.train()

    #     test_sampler = f3dasm.sampling.SobolSequence(
    #         design=data_parameter_domain, seed=0)

    #     test_x = torch.tensor(test_sampler.get_samples(
    #         numsamples=500).get_input_data().values).to(torch.float32)

    #     with torch.no_grad(), gpytorch.settings.fast_pred_var():
    #         observed_pred = surrogate.predict(test_x=test_x)

    #     exact_y = data_fun(test_x)

        # df = mfb.utils.gp_metrics(
        #     scaler=scaler,
        #     exact_y=exact_y.flatten(),
        #     observed_pred=observed_pred,
        # )

    #     design.set('pre_opt_r2', df['2']['R^2_p'])
    # else:
    #     design.set('pre_opt_r2', np.nan)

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
            visualize_iteration=visualize_iteration,
            input_distance_threshold=optimization_input_distance_threshold,
            input_distance_threshold_end=optimization_input_distance_threshold_end,
            save_r2=save_r2,
            gp_initialization=regression_gp_initialization,
            acq_opt_iterations=optimization_acq_opt_iterations,
            r2_threshold=optimization_gpi_r2_threshold,
            n_check_factor=optimization_gpi_n_check_factor,
            # verbose_outer_loop=True,
        )
    else:
        optimization_parameters = optimization_parameters_class(
            regressor=regressor_class,
            acquisition=optimization_acquisition_class,
            regressor_hyperparameters=regression_parameters,
            acquisition_hyperparameters=optimization_acquisition_parameters,
            hyperparameter_selection=optimization_hyperparameter_selection,
            # bma=optimization_regression_bma,
            visualize_iteration=visualize_iteration,
            input_distance_threshold_lf=optimization_input_distance_threshold_lf,
            input_distance_threshold=optimization_input_distance_threshold,
            input_distance_threshold_end_lf=optimization_input_distance_threshold_end_lf,
            input_distance_threshold_end=optimization_input_distance_threshold_end,
            save_r2=save_r2,
            gp_initialization=regression_gp_initialization,
            acq_opt_iterations=optimization_acq_opt_iterations,
            verbose_outer_loop=verbose_outer_loop,
            fidelity_selection_control=optimization_fidelity_selection_control,
            fidelity_selection_adaptive=optimization_fidelity_selection_adaptive,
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

    start = time.time()

    optimization_result = mfb.run_optimization_with_doe(
        optimizer=optimizer,
        function=optimization_function,
        iterations=optimization_iterations,
        samples=optimization_initial_doe,
        samples_bounds=data_bounds,
        budget=optimization_budget,
        jobnumber=design.job_number,
    )

    end = time.time()

    design.set('opt_time', end - start)

    logging.info('job %d optimal design = %s, optimal objective = %s' %
                 (design.job_number, optimization_result['x_rec'], optimization_result['y_rec']))
    # design.set('x_rec', optimization_result['x_rec'])
    design.set('y_rec', optimization_result['y_rec'])

    return design


if __name__ == "__main__":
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
            'data_dimensionality': 3,
            'data_seed': 0,
            'data_fun_name': 'SobolGstar',
            'data_aug_type': 'noise',
            'data_aug_coeff': 0.8,
            'data_hf_aug_coeff': 1.,
            'data_initial_doe_size_hf': 128,
            'data_initial_doe_size_lf': 128,
            'data_target_corr': 1.,
            'data_sampling_type': 'Saltelli',
            'regression_seed': 0,
            'regression_type': 'Sogpr',
            'regression_covar_base_name': 'MaternKernel',
            'regression_mll_restarts': 1,
            'regression_gp_initialization': 0,
            'optimization_lf_cost': 0.25,
            # optimization_acquisition_type values: standard acqs, adaptive (cannot be combined with fixed hps)
            # 'optimization_acquisition_type': 'UpperConfidenceBound',
            # 'optimization_acquisition_type': 'ExpectedImprovement',
            'optimization_acquisition_type': 'LogExpectedImprovement',
            # 'optimization_acquisition_type': 'ProbabilityOfImprovement',
            # 'optimization_acquisition_type': 'LogProbabilityOfImprovement',
            # 'optimization_acquisition_type': 'ThompsonSampling',
            # 'optimization_acquisition_type': 'adaptive',
            'optimization_acquisition_beta': 0.0,
            # 'optimization_acquisition_beta': 2.0,
            'optimization_acq_fidelity_terms': 'No_terms',
            # optimization_hyperparameter_selection values: fixed (cannot be combined with adaptive acq), multinomial, random, scheduling
            # 'optimization_hyperparameter_selection': 'multinomial',
            # 'optimization_hyperparameter_selection': 'random',
            'optimization_hyperparameter_selection': 'fixed',
            'optimization_regression_bma': False,
            'optimization_iterations': 1,
            'optimization_budget': 1,
            'optimization_input_distance_threshold_lf': 'no_threshold',
            # 'optimization_input_distance_threshold_lf': .15,
            'optimization_input_distance_threshold_end_lf': 'adaptive_threshold',
            'optimization_input_distance_threshold': 'no_threshold',
            # 'optimization_input_distance_threshold': .25,
            'optimization_input_distance_threshold_end': 'adaptive_threshold',
            'optimization_fidelity_selection_control': True,
            'optimization_fidelity_selection_adaptive': False,
            'optimization_acq_optimizer_type': 'Adam',
            'optimization_acq_restarts': 1,
            'optimization_gpi_r2_threshold': -1e6,
            'optimization_gpi_n_check_factor': 1.05,
        },
        dict_output={
            'y_rec': np.nan,
        },
        jobnumber=0
    )

    optimization_initial_doe_prescribed_path_lf = '/home/leoguo/GitHub/MFB/studies/_datasets/3D/SobolGstar_seed0_1.0corr_N640.csv'
    optimization_initial_doe_prescribed_path_hf = '/home/leoguo/GitHub/MFB/studies/_datasets/3D/SobolGstar_seed0_1.0corr_N640.csv'
    optimization_initial_doe_prescribed = [
        pd.read_csv(optimization_initial_doe_prescribed_path_lf,
                    header=[0, 1], index_col=0),
        pd.read_csv(optimization_initial_doe_prescribed_path_hf,
                    header=[0, 1], index_col=0),
    ]

    data_S1_target = .6
    data_S2_target = .3

    data_V_target = .1

    data_dimensionality = 3

    # data_Si_target_list = [
    #     (2 / (1 + data_S1_target)
    #      ) ** (1 / (data_dimensionality - 1)) - 1
    # ] * (data_dimensionality - 1)

    data_Vi_target_list = [
        ((1 + data_V_target) / ((1 + data_V_target * data_S1_target) * (1 + data_V_target * data_S2_target))
         ) ** (1 / (data_dimensionality - 2)) - 1
    ] * (data_dimensionality - 2)

    data_Vi_target = np.array(
        [data_V_target * data_S1_target] +
        [data_V_target * data_S2_target] + data_Vi_target_list
        # [data_S1_target] + data_Si_target_list
    )

    design = benchmark_bo_function(
        design,
        # data_initial_regional=True,
        # visualize_iteration=True,
        # verbose_training=True,
        # verbose_acquisition=True,
        # optimization_initial_doe_prescribed=optimization_initial_doe_prescribed,
        # nested_data=False,
        verbose_outer_loop=True,
        data_Vi_target=data_Vi_target,
    )
    # logging.info(design.output_data)

    plt.show()
