import gpytorch
import torch
import f3dasm
import numpy as np
import multiprocessing as mp

from config import Config

import mfb

from mfb.functions.fidelity_augmentors import BiasedBaseFun, NoiseInterpolator, NoisyBaseFun, Scale


def scale_factor(input_row: np.ndarray) -> np.ndarray:
    input_row_scaled = 4. * input_row - 1.
    return input_row_scaled


def execute_parellel(
        config,
        log,
        regressor_name: str,
        function_name: str,
        aug_type: str,
        dimensionality: int,
        aug_coefficient: float,
        lf_cost: float,
        trial: int,
):
    pass


def execute(
        design: f3dasm.Design,
        config: Config,
        # log,
        # regressor_name: str,
        # function_name: str,
        # aug_type: str,
        # dimensionality: int,
        # aug_coefficient: float,
        # lf_cost: float,
        # trial: int,
):

    trial = design.get('trial')
    dimensionality = design.get('dimensionality')
    regressor_name = design.get('regressor_name')
    aug_type = design.get('aug_type')
    function_name = design.get('function_name')
    aug_coefficient = design.get('aug_coefficient')
    lf_cost = design.get('lf_cost')

    hf_fraction_replaced = 0.2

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
    domain = f3dasm.make_nd_continuous_domain(
        bounds=bounds, dimensionality=dimensionality)

    fun_class: f3dasm.Function = mfb.functions.find_function(function_name)
    fun = fun_class(dimensionality=dimensionality,
                    scale_bounds=bounds, seed=seed, offset=False)

    sampler_class: f3dasm.Sampler = getattr(
        mfb.sampling, config.hyperparameters.sampler_name)
    sampler = sampler_class(design=domain, seed=seed)

    kernel = torch.nn.ModuleList([
        gpytorch.kernels.ScaleKernel(
            getattr(gpytorch.kernels, config.hyperparameters.kernel_name)()),
        gpytorch.kernels.ScaleKernel(
            getattr(gpytorch.kernels, config.hyperparameters.kernel_name)()),
    ])

    mean = torch.nn.ModuleList([
        getattr(gpytorch.means, config.hyperparameters.mean_name)(),
        getattr(gpytorch.means, config.hyperparameters.mean_name)(),
    ])

    if data_fidelity_structure == 'single':
        kernel = kernel[0]
        mean = mean[0]
        number_of_samples = number_of_samples
        acquisition_name = 'UpperConfidenceBound'
        optimizer_name = 'BayesianOptimizationTorch'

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

    regressor_class = getattr(mfb.machinelearning.gpr, regressor_name)

    regressor_parameters_class = getattr(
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
        sampler = mfb.sampling.SobolSequence_torch(design=domain, seed=seed)

    else:
        iterations = config.hyperparameters.iterations
        fidelity_functions = []
        multifidelity_samplers = []
        sampler = []

        for i, aug_coefficient in enumerate(aug_coefficients):

            if aug_type == 'noise':
                noise_augmentor = NoiseInterpolator(
                    noise_var=1., aug_coeff=aug_coefficient)
            else:
                scale_augmentor = Scale(
                    aug_coeff=aug_coefficient, scale_factor=scale_factor)

            if i == 0:
                if aug_type == 'noise':
                    fidelity_function = NoisyBaseFun(
                        seed=seed,
                        base_fun=fun,
                        dimensionality=dimensionality,
                        noise_augmentor=noise_augmentor,
                    )

                else:
                    fidelity_function = BiasedBaseFun(
                        seed=seed,
                        base_fun=fun,
                        dimensionality=dimensionality,
                        scale_augmentor=scale_augmentor,
                    )

            else:
                fidelity_function = fun

            sampler_fid = mfb.sampling.SobolSequence_torch(
                design=domain, seed=seed)

            fidelity_functions.append(fidelity_function)
            multifidelity_samplers.append(sampler)
            sampler.append(sampler_fid)

        multifidelity_function = mfb.functions.MultiFidelityFunction(
            fidelity_functions=fidelity_functions,
            fidelity_parameters=aug_coefficients,
            costs=costs,
        )

        objective_function = multifidelity_function

    acquisition_class = getattr(
        mfb.machinelearning.acquisition_functions, acquisition_name)

    optimizer_parameters_class = getattr(
        mfb.optimization, optimizer_name + '_Parameters')
    optimizer_parameters = optimizer_parameters_class(
        regressor=regressor_class,
        regressor_hyperparameters=regressor_parameters,
        acquisition=acquisition_class,
        acquisition_hyperparameters=mfb.optimization.Acquisition_Parameters(),
        n_init=number_of_samples,
        visualize_gp=False,
    )

    optimizer_parameters.regressor_hyperparameters_sogpr = mfb.machinelearning.gpr.Sogpr_Parameters()

    optimizer_class: f3dasm.Optimizer = getattr(
        mfb.optimization, optimizer_name)
    optimizer = optimizer_class(
        data=f3dasm.ExperimentData(design=domain), seed=seed)
    optimizer.parameter = optimizer_parameters

    options = {
        "optimizer": optimizer,
        "function": objective_function,
        "sampler": sampler,
        "iterations": iterations,
        "seed": seed,
        "number_of_samples": number_of_samples,
    }

    if data_fidelity_structure == 'multi':
        options.update(dict(budget=budget))

    if data_fidelity_structure == 'single':
        result = f3dasm.run_optimization(**options)
        # result = [result, result.data.data.output.min().values]
        result = result.data.data.output.min().values
        # result.data.to_csv(objective_function.name + '.csv')
    else:
        result = mfb.run_multi_fidelity_optimization(**options)
        # result[0].data.to_csv(objective_function.fidelity_functions[-1].name + '_lf.csv')
        # result[-1].data.to_csv(objective_function.fidelity_functions[-1].name + '_hf.csv')

    design.set('history', result[-1])

    return design
