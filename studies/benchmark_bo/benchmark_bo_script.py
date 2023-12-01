import logging
import gpytorch
from matplotlib import pyplot as plt
import torch
import f3dasm
import numpy as np
import mfb


def benchmark_bo_function(
    design: f3dasm.Design,
    data_initial_regional: bool = False,
    visualize_iteration: bool = False,
    optimization_budget_override: int = None,
):

    #######################
    # Parameters: level 1 #
    #######################

    # Data-related
    # design
    data_aug_coeff = design.get('data_aug_coeff')
    data_dimensionality = design.get('data_dimensionality')

    # meta
    data_analytic = True

    # Regression-related
    # design
    regression_type = design.get('regression_type')
    regression_covar_base_name = design.get('regression_covar_base_name')
    regression_noise_fix = design.get('regression_noise_fix')

    # meta
    regression_training_iter = 150
    regression_opt_kwargs = dict(lr=0.1)
    regression_opt_class = torch.optim.Adam
    regression_likelihood_class = gpytorch.likelihoods.GaussianLikelihood
    regression_mean_base_class = gpytorch.means.ZeroMean
    regression_kernel_ard_num_dims = 1

    # Optimization-related
    # design
    optimization_acquisition_type = design.get('optimization_acquisition_type')
    optimization_lf_cost = design.get('optimization_lf_cost')
    optimization_trial = design.get('optimization_trial')
    optimization_hyperparameter_selection = design.get(
        'optimization_hyperparameter_selection')
    optimization_regression_bma = design.get('optimization_regression_bma')
    optimization_acquisition_exploration = design.get(
        'optimization_acquisition_exploration')

    # meta
    optimization_maximize = False

    #######################
    # Parameters: level 2 #
    #######################

    # Data-related
    # derivative
    if regression_type == 'Sogpr':
        data_initial_doe_size_hf = min(4 ** data_dimensionality, 64)
    else:
        data_initial_doe_size_hf = min(4 ** data_dimensionality // 2, 32)
    design.set('n_init_hf', data_initial_doe_size_hf)

    data_initial_doe_size_lf = int(
        data_initial_doe_size_hf / optimization_lf_cost  # 1/2 of initial HF DoE replaced
    )

    if regression_type == 'Sogpr':
        design.set('n_init_lf', 0)
    else:
        design.set('n_init_lf', data_initial_doe_size_lf)

    data_seed = optimization_trial

    if data_analytic:
        # design
        data_aug_type = design.get('data_aug_type')
        data_fun_name = design.get('data_fun_name')

        # meta
        data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))
        regional_data_bounds = np.tile([0.1, 0.3], (data_dimensionality, 1))

    # Regression-related
    # derivative
    regression_covar_base_class = getattr(
        gpytorch.kernels, regression_covar_base_name
    )

    # Optimization-related
    # derivative
    optimization_iterations = min(30 * 5 ** (data_dimensionality - 1), 750)
    design.set("optimization_iterations", optimization_iterations)
    if optimization_budget_override is None:
        optimization_budget = min(6 * 5 ** (data_dimensionality - 1), 150)
    else:
        optimization_budget = optimization_budget_override
    design.set("optimization_budget", optimization_budget)

    if "ImprovementInterpolation" in optimization_acquisition_type:
        beta = 5. - 3 * optimization_acquisition_exploration
    elif "UpperConfidenceBound" in optimization_acquisition_type:
        beta = optimization_acquisition_exploration
    else:
        beta = -optimization_acquisition_exploration
    design.set("optimization_acquisition_beta", beta)

    #######################
    # Parameters: level 3 #
    #######################

    # Data-related
    # derivative
    if data_analytic:
        data_fun_class = [
            f for f in mfb.functions.FUNCTIONS if f.__name__ == data_fun_name
        ][0]
        data_fun = data_fun_class(
            dimensionality=data_dimensionality,
            scale_bounds=data_bounds,
            offset=False,
        )
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=regional_data_bounds if data_initial_regional else data_bounds,
            dimensionality=data_dimensionality,
        )
    else:
        # To be implemented accordingly
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=...,
            dimensionality=data_dimensionality,
        )

    # Regression-related
    # derivative
    regression_parameters_class = getattr(
        mfb.machinelearning.gpr, regression_type + '_Parameters'
    )
    regressor_class = getattr(mfb.machinelearning.gpr, regression_type)
    # regression_noise_fix = not (data_aug_type == 'noise')
    # regression_noise_fix = regression_type == "Sogpr" or not (
    #     data_aug_type == 'noise')

    if regression_type in ["Cokgj", "Cokgd"]:
        if regression_type == "Cokgj":
            regression_noise_fix = 0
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

    # Optimization-related
    # derivative
    optimization_acquisition_parameters = mfb.optimization.Acquisition_Parameters(
        best_f=-np.inf if optimization_maximize else np.inf,
        maximize=optimization_maximize,
        beta=beta,
    )

    if regression_type == "Sogpr":
        optimization_iterations = optimization_budget
        optimization_budget = None

        optimization_acquisition_class = getattr(
            mfb.machinelearning.acquisition_functions, optimization_acquisition_type
        )
        optimization_parameters_class = mfb.optimization.BayesianOptimizationTorch_Parameters
        optimizer_class = mfb.optimization.BayesianOptimizationTorch
    else:
        optimization_acquisition_class = mfb.machinelearning.acquisition_functions.VFUpperConfidenceBound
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
        noise_fix=regression_noise_fix,
        opt_algo=regression_opt_class,
        opt_algo_kwargs=regression_opt_kwargs,
        training_iter=regression_training_iter,
    )

    # Optimization-related
    # derivative
    fidelity_functions = []

    for aug_coeff in [data_aug_coeff, 1.]:
        if data_analytic:
            if data_aug_type == 'noise':
                noise_augmentor = mfb.functions.NoiseInterpolator(
                    noise_var=1., aug_coeff=aug_coeff,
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
            fidelity_function = ...
            pass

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
    if data_analytic:
        for fidelity_function, numsamples in zip(
            fidelity_functions,
            [data_initial_doe_size_lf, data_initial_doe_size_hf]
        ):
            sampler = mfb.sampling.SobolSequence_torch(
                design=data_parameter_domain, seed=data_seed
            )
            samples = sampler.get_samples(numsamples=numsamples)
            samples_output = fidelity_function(samples.get_input_data())
            samples.add_output(output=samples_output)
            optimization_fidelity_initial_does.append(samples)
    else:
        # To be implemented accordingly
        data_initial_doe_size_lf
        data_initial_doe_size_hf
        optimization_fidelity_initial_does = ...
        pass

    if regression_type == "Sogpr":
        optimization_initial_doe = optimization_fidelity_initial_does[1]
    else:
        optimization_initial_doe = optimization_fidelity_initial_does

    #######################
    # Parameters: level 5 #
    #######################

    # Optimization-related
    # derivative
    optimization_parameters = optimization_parameters_class(
        regressor=regressor_class,
        acquisition=optimization_acquisition_class,
        regressor_hyperparameters=regression_parameters,
        acquisition_hyperparameters=optimization_acquisition_parameters,
        hyperparameter_selection=optimization_hyperparameter_selection,
        bma=optimization_regression_bma,
        visualize_iteration=visualize_iteration,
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
        budget=optimization_budget,
        jobnumber=design.job_number,
    )

    # design.set('x_rec', optimization_result['x_rec'])
    design.set('y_rec', optimization_result['y_rec'])

    return design


if __name__ == "__main__":

    design = f3dasm.Design(
        dict_input={
            'data_dimensionality': 1,
            'data_fun_name': 'Schwefel',
            'data_aug_type': 'noise',
            'data_aug_coeff': 1.0,
            'regression_type': 'Sogpr',
            'regression_covar_base_name': 'RBFKernel',
            'regression_noise_fix': True,
            'optimization_trial': 1,
            'optimization_lf_cost': 1.0,
            'optimization_acquisition_type': 'UpperConfidenceBound',
            'optimization_acquisition_exploration': 0.,
            'optimization_hyperparameter_selection': 'fixed',
            'optimization_regression_bma': False,
        },
        dict_output={
            'y_rec': np.nan,
        },
        jobnumber=0
    )

    design = benchmark_bo_function(
        design, data_initial_regional=True, visualize_iteration=True, optimization_budget_override=15,)
    logging.info(design.output_data)

    plt.show()
