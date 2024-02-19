import logging
import os
import time
import gpytorch
from matplotlib import pyplot as plt
from mfb.utils import plot_mll
from sklearn.preprocessing import StandardScaler
import torch
import f3dasm
import numpy as np
import mfb


def benchmark_gpr_function(
    design: f3dasm.Design,
    data_initial_regional: bool = False,
    hf_aug_coeff: float = 1.,
    verbose_training=False,
    visualize_gpr=False,
    visualize_mll=False,
):
    start = time.time()

    #######################
    # Parameters: level 1 #
    #######################

    # Data-related
    # design
    data_aug_coeff = design.get('data_aug_coeff')
    data_dimensionality = design.get('data_dimensionality')
    data_training_size_lf = design.get('data_training_size_lf')
    data_training_size_hf = design.get('data_training_size_hf')
    data_seed = design.get('data_seed')

    # meta
    data_analytic = True
    data_test_size_hf = 500

    # Regression-related
    # design
    regression_seed = design.get('regression_seed')
    regression_type = design.get('regression_type')
    regression_covar_base_name = design.get('regression_covar_base_name')
    regression_noise_fix = design.get('regression_noise_fix')
    regression_noise_lf_fix = design.get('regression_noise_lf_fix')
    regression_outputscale_lf_fix = design.get('regression_outputscale_lf_fix')
    regression_lengthscale_lf_fix = design.get('regression_lengthscale_lf_fix')
    regression_noise_hf_fix = design.get('regression_noise_hf_fix')
    regression_outputscale_hf_fix = design.get('regression_outputscale_hf_fix')
    regression_lengthscale_hf_fix = design.get('regression_lengthscale_hf_fix')
    regression_rho_fix = design.get('regression_rho_fix')
    regression_covar_factor_fix = design.get('regression_covar_factor_fix')

    # meta
    regression_training_iter = 150
    regression_opt_kwargs = dict(lr=0.1)
    regression_opt_class = torch.optim.Adam
    regression_likelihood_class = gpytorch.likelihoods.GaussianLikelihood
    regression_mean_base_class = gpytorch.means.ZeroMean
    regression_kernel_ard_num_dims = 1

    #######################
    # Parameters: level 2 #
    #######################

    # Data-related
    # derivative

    # if regression_type == 'Sogpr':
    #     design.set('data_training_size_lf', 0)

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

    fix_name_value_list = []
    if regression_noise_fix:
        fix_name_value_list.append(('noise', 1e-6))
    if regression_noise_lf_fix:
        fix_name_value_list.append(('noise_lf', 1e-6))
    if regression_outputscale_lf_fix:
        fix_name_value_list.append(('outputscale_lf', 1.))
    if regression_lengthscale_lf_fix:
        fix_name_value_list.append(('lengthscale_lf', .2))
    if regression_noise_hf_fix:
        fix_name_value_list.append(('noise_hf', 1e-6))
    if regression_outputscale_hf_fix:
        fix_name_value_list.append(('outputscale_hf', 1.))
    if regression_lengthscale_hf_fix:
        fix_name_value_list.append(('lengthscale_hf', .2))
    if regression_rho_fix:
        fix_name_value_list.append(('rho', 1.))
    if regression_covar_factor_fix:
        fix_name_value_list.append(('covar_factor', 1.))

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
    torch.manual_seed(seed=regression_seed)

    regression_parameters_class = getattr(
        mfb.machinelearning.gpr, regression_type + '_Parameters'
    )
    regression_class = getattr(mfb.machinelearning.gpr, regression_type)

    if regression_type in ["Cokgj", "Cokgd"]:
        # if regression_type == "Cokgj":
        #     regression_noise_fix = 0
        # Note: no fidelity mixture
        regression_mean = torch.nn.ModuleList([
            regression_mean_base_class(),
            regression_mean_base_class(),
        ])
        # Note: no fidelity mixture
        regression_covar = torch.nn.ModuleList([
            gpytorch.kernels.ScaleKernel(
                regression_covar_base_class(
                    ard_num_dims=regression_kernel_ard_num_dims,
                )
            ),
            gpytorch.kernels.ScaleKernel(
                regression_covar_base_class(
                    ard_num_dims=regression_kernel_ard_num_dims,
                )
            ),
        ])
    else:
        regression_mean = regression_mean_base_class()
        regression_covar = gpytorch.kernels.ScaleKernel(
            regression_covar_base_class(
                ard_num_dims=regression_kernel_ard_num_dims,
            )
        )

    #######################
    # Parameters: level 4 #
    #######################

    # Data-related
    # derivative
    test_sampler = f3dasm.sampling.SobolSequence(
        design=data_parameter_domain, seed=0)

    test_x = torch.tensor(test_sampler.get_samples(
        numsamples=data_test_size_hf).get_input_data().values).to(torch.float32)

    if regression_type in ["Cokgj", "MultitaskGPR"]:
        test_x = [torch.empty(0, data_dimensionality), test_x]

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
        verbose_training=verbose_training,
    )

    ###

    fidelity_functions = []

    for aug_coeff in [data_aug_coeff, hf_aug_coeff]:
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

    regression_train_data_list = []
    scalers = []
    if data_analytic:
        for fidelity, (fidelity_function, numsamples) in enumerate(zip(
            fidelity_functions,
            [data_training_size_lf, data_training_size_hf]
        )):
            sampler = mfb.sampling.SobolSequence_torch(
                design=data_parameter_domain, seed=data_seed
            )
            samples = sampler.get_samples(numsamples=numsamples)

            # output = fidelity_function(samples)
            samples.add_output(output=fidelity_function(samples))

            train_x = torch.tensor(
                samples.get_input_data().values)

            train_y = torch.tensor(
                samples.get_output_data().values.flatten())

            # Scaling the output
            if fidelity == 0:
                scaler = StandardScaler()
                scaler.fit(train_y.numpy()[:, None])
                scalers.append(scaler)
            else:
                scalers.append(scaler)

            train_y_scaled = torch.tensor(
                scaler.transform(train_y.numpy()[:, None]).flatten())

            samples.add_output(output=train_y_scaled)
            # if fidelity == 0:
            #     fidelity_name = 'lf'
            # else:
            #     fidelity_name = 'hf'
            # samples.data.data.to_csv(
            #     '/home/leoguo/GitHub/MFB/studies/benchmark_gpr/r2_study_datasets/%d_%d_%d_%s.csv' % (data_training_size_lf, data_training_size_hf, data_seed, fidelity_name))
            regression_train_data_list.append(samples)
    else:
        # To be implemented accordingly
        data_training_size_lf
        data_training_size_hf
        regression_train_data_list = ...
        pass

    if regression_type == "Sogpr":
        regression_train_data = regression_train_data_list[1]
    else:
        regression_train_data = regression_train_data_list

    #####################
    # Regression result #
    #####################

    # Regression-related
    # derivative

    regressor = regression_class(
        train_data=regression_train_data,
        design=data_parameter_domain,
        parameter=regression_parameters,
    )

    surrogate = regressor.train(
        fix_name_value_list=fix_name_value_list,
    )

    if visualize_mll:
        plot_mll(model=surrogate.model, train_x=regressor.train_x,
                 train_y_scaled=regressor.train_y, regression_type=regression_type)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = surrogate.predict(test_x=test_x, scalers=scalers)
    if regression_type == 'Cokgd':
        observed_pred = observed_pred[1]
    if regression_type in ['Cokgj', 'MultitaskGPR']:
        exact_y = data_fun(test_x[1])
    else:
        exact_y = data_fun(test_x)

    df = mfb.utils.gp_metrics(
        scaler=scaler,
        exact_y=exact_y.flatten(),
        observed_pred=observed_pred,
    )

    if regression_type == 'Sogpr':
        scalers = scalers[1]

    if visualize_gpr:
        mfb.utils.plot_iteration(
            function=data_fun,
            train_data=regression_train_data,
            surrogate=surrogate,
            scaler=scalers,
            scale_training_data=True,
            regression_type=regression_type,
        )

    if regression_type != 'Sogpr':
        y_lf = regression_train_data[0].get_output_data().values
        y_hf = regression_train_data[1].get_output_data().values

        n_min = min(len(y_lf), len(y_hf))

        fidelity_corrcoeff = np.corrcoef(
            y_lf[:n_min].flatten(), y_hf[:n_min].flatten())

        design.set('fidelity_corrcoeff', fidelity_corrcoeff[0, 1])
    else:
        design.set('fidelity_corrcoeff', 1.)

    design.set('mse', df['2']['mean p-error'])
    design.set('r2', df['2']['R^2_p'])

    end = time.time()
    logging.info("job %d execution time: %f" %
                 (design.job_number, end - start))

    return design


if __name__ == "__main__":

    design = f3dasm.Design(
        dict_input={
            'data_dimensionality': 1,
            'data_fun_name': 'AlpineN2',
            'data_aug_type': 'bias',
            'data_aug_coeff': 0.8,
            'data_training_size_lf': 32,
            'data_training_size_hf': 8,
            'data_seed': 0,
            'regression_seed': 0,
            'regression_type': 'Cokgj',
            'regression_covar_base_name': 'RBFKernel',
            'regression_noise_fix': 0,
            'regression_noise_lf_fix': 0,
            'regression_outputscale_lf_fix': 1,
            'regression_lengthscale_lf_fix': 0,
            'regression_noise_hf_fix': 1,
            'regression_outputscale_hf_fix': 1,
            'regression_lengthscale_hf_fix': 0,
            'regression_rho_fix': 0,
            'regression_covar_factor_fix': 0,
        },
        dict_output={
            'r2': np.nan,
        },
        jobnumber=0
    )

    design = benchmark_gpr_function(
        design=design,
        data_initial_regional=False,
        # hf_aug_coeff=.99,
        # verbose_training=True,
        # visualize_gpr=True,
        # visualize_mll=True,
    )
    logging.info(design.output_data)

    plt.show()
