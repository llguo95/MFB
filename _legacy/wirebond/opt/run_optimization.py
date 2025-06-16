import gpytorch
import torch
import f3dasm
import numpy as np

import pandas as pd

import random

import mfb


def execute(
        config,
        log,
        regressor_name: str,
        trial: int,
        aug_coefficient: float,
):

    # 0.5 # Fraction of high-fidelity initial DoE points from SF case replaced by low-fidelity initial DoE points in MF case
    hf_fraction_replaced = config.hyperparameters.hf_fraction_replaced
    # 2 # dimensionality of Wirebond problem (can be adjusted)
    dimensionality = config.hyperparameters.dimensionality
    # 0.6 #TODO: experimentally determine lf_cost for Wirebond problem
    lf_cost = config.hyperparameters.lf_cost
    fun = mfb.functions.Wirebond_function(
        aug_coefficient=1.)  # High fidelity Wirebond black box

    number_of_samples = int(4 ** dimensionality)

    budget = int(4 ** dimensionality)

    aug_coefficients = [aug_coefficient, 1.]
    costs = [lf_cost, 1.]
    if regressor_name == 'Sogpr':
        data_fidelity_structure = 'single'
    else:
        data_fidelity_structure = 'multi'

    if config.hyperparameters.seed == -1:
        seed = np.random.randint(low=0, high=1e5)
    else:
        seed = trial

    # log.info("RANDOM SEED = %d" % seed)

    bounds = np.tile([0.0, 1.0], (dimensionality, 1))
    design = f3dasm.make_nd_continuous_design(
        bounds=bounds, dimensionality=dimensionality)

    design.input_space[0].name = 'Wire_Thickness'
    design.input_space[1].name = 'Foot_Length'

    design.output_space[0].name = 'max_AEPS'

    kernel = torch.nn.ModuleList([
        gpytorch.kernels.ScaleKernel(f3dasm.find_class(
            gpytorch.kernels, config.hyperparameters.kernel_name)()),
        gpytorch.kernels.ScaleKernel(f3dasm.find_class(
            gpytorch.kernels, config.hyperparameters.kernel_name)()),
    ])

    mean = torch.nn.ModuleList([
        f3dasm.find_class(gpytorch.means, config.hyperparameters.mean_name)(),
        f3dasm.find_class(gpytorch.means, config.hyperparameters.mean_name)(),
    ])

    samples = f3dasm.ExperimentData(design=design)

    if data_fidelity_structure == 'single':
        kernel = kernel[0]
        mean = mean[0]
        number_of_samples = number_of_samples
        acquisition_name = 'UpperConfidenceBound'
        optimizer_name = 'BayesianOptimizationTorch'
        # samples.data = pd.read_csv('/home/leoguo/Documents/GitHub/MFB/studies/wirebond/opt/sample_doe_sfbo.csv', index_col=0)

        doe_csv = pd.read_csv(
            '/home/leoguo/Documents/GitHub/MFB/studies/wirebond/opt/sample_doe_sfbo.csv', index_col=0)

        input_arr = doe_csv.values[1:, 1:3]
        output_arr = doe_csv.values[1:, -1][:, None]

        ids = random.sample(range(len(input_arr)), 5)

        input_arr_samples = input_arr[ids]
        output_arr_samples = output_arr[ids]

        samples.add_numpy_arrays(input_arr_samples, output_arr_samples)

    else:
        if regressor_name == 'MultitaskGPR':
            kernel = kernel[0]
            mean = mean[0]
        number_of_lf_samples = int(
            np.ceil(hf_fraction_replaced / lf_cost * 4 ** dimensionality))
        number_of_hf_samples = int(
            np.ceil((1 - hf_fraction_replaced) * 4 ** dimensionality))

        number_of_samples = [number_of_lf_samples, number_of_hf_samples]
        acquisition_name = 'VFUpperConfidenceBound'
        optimizer_name = 'MFBayesianOptimizationTorch'
        samples.add(pd.read_csv('sample_doe_mfbo.csv'))

    regressor_class = f3dasm.find_class(
        mfb.machinelearning.gpr, regressor_name)

    regressor_parameters_class = f3dasm.find_class(
        mfb.machinelearning.gpr, regressor_name + '_Parameters')
    regressor_parameters = regressor_parameters_class(
        kernel=kernel,
        mean=mean,
        noise_fix=False,  # not config.aug_type == 'noise',
        training_iter=150,
        verbose_training=False,
        opt_algo_kwargs=dict(lr=0.1)
    )

    if data_fidelity_structure == 'single':
        iterations = min(config.hyperparameters.iterations, budget)
        objective_function = fun

    else:
        iterations = config.hyperparameters.iterations
        fidelity_functions = []

        for i, aug_coefficient in enumerate(aug_coefficients):

            if i == 0:
                fidelity_function = mfb.functions.Wirebond_function(
                    aug_coefficient=aug_coefficient)

            else:
                fidelity_function = fun

            fidelity_functions.append(fidelity_function)

        multifidelity_function = mfb.functions.MultiFidelityFunction(
            fidelity_functions=fidelity_functions,
            fidelity_parameters=aug_coefficients,
            costs=costs,
        )

        objective_function = multifidelity_function

    acquisition_class = f3dasm.find_class(
        mfb.machinelearning.acquisition_functions, acquisition_name)

    optimizer_parameters_class = f3dasm.find_class(
        mfb.optimization, optimizer_name + '_Parameters')
    optimizer_parameters = optimizer_parameters_class(
        regressor=regressor_class,
        regressor_hyperparameters=regressor_parameters,
        acquisition=acquisition_class,
        acquisition_hyperparameters=mfb.optimization.Acquisition_Parameters(),
        n_init=len(samples.data),
        visualize_gp=False,
    )

    optimizer_parameters.regressor_hyperparameters_sogpr = mfb.machinelearning.gpr.Sogpr_Parameters()

    optimizer_class: f3dasm.Optimizer = f3dasm.find_class(
        mfb.optimization, optimizer_name)
    optimizer = optimizer_class(
        data=f3dasm.ExperimentData(design=design), seed=seed)
    optimizer.parameter = optimizer_parameters

    # Set function seed
    # function.set_seed(seed)
    optimizer.set_seed(seed)

    options = {
        "optimizer": optimizer,
        "function": objective_function,
        "iterations": iterations,
        "seed": seed,
        "number_of_samples": number_of_samples,
    }

    if data_fidelity_structure == 'multi':
        options.update(dict(budget=budget))

    # if data_fidelity_structure == 'single':
    #     result = mfb.run_optimization.run_optimization_with_doe(
    #         optimizer=optimizer,
    #         function=objective_function,
    #         iterations=iterations,
    #         samples=samples,
    #     )
    #     # result = f3dasm.run_optimization(**options)
    #     result = [result, result.data.output.min().values]
    #     # result.data.to_csv(objective_function.name + '.csv')
    # else:
    #     result = mfb.run_multi_fidelity_optimization(**options)
    #     # result[0].data.to_csv(objective_function.fidelity_functions[-1].name + '_lf.csv')
    #     # result[-1].data.to_csv(objective_function.fidelity_functions[-1].name + '_hf.csv')

    result = mfb.run_optimization.run_optimization_with_doe(
        optimizer=optimizer,
        function=objective_function,
        iterations=iterations,
        samples=samples,
    )

    result.data.output = optimizer.scaler.inverse_transform(result.data.output)

    result = [result, optimizer.scaler.inverse_transform(
        result.data.output.min().values[:, None])]

    return result
