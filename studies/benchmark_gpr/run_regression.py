import f3dasm
import numpy as np
import gpytorch
import torch
import matplotlib.pyplot as plt
from config import Config
from typing import Any
from generate_train_data import train_data_multi_fidelity_noise, train_data_single_fidelity

import mfb


def execute_legacy(
        config: Config,
        log: Any,
        regressor_name: str,
        function_name: str,
        aug_type: str,
        dimensionality: int,
        aug_coefficient: float,
        hf_fraction_replaced: float,
        trial: int,
):

    if config.hyperparameters.seed == -1:
        seed = np.random.randint(low=0, high=1e5)
    else:
        seed = trial

    # log.info("RANDOM SEED = %d" % seed)

    bounds = np.tile([0.0, 1.0], (dimensionality, 1))
    design = f3dasm.make_nd_continuous_design(
        bounds=bounds, dimensionality=dimensionality)

    if regressor_name == 'Cokgd':
        regressor_class = getattr(mfb.machinelearning.gpr, 'Sogpr')
        param_class = getattr(mfb.machinelearning.gpr, 'Sogpr_Parameters')
    else:
        regressor_class = getattr(mfb.machinelearning.gpr, regressor_name)
        param_class = getattr(mfb.machinelearning.gpr,
                              regressor_name + '_Parameters')

    sampler_class: f3dasm.Sampler = getattr(
        mfb.sampling, config.hyperparameters.sampler_name)
    sampler = sampler_class(design=design, seed=seed)

    kernel = [
        gpytorch.kernels.ScaleKernel(
            getattr(gpytorch.kernels, config.hyperparameters.kernel_name)()),
        gpytorch.kernels.ScaleKernel(
            getattr(gpytorch.kernels, config.hyperparameters.kernel_name)()),
    ]

    mean = [
        getattr(gpytorch.means, config.hyperparameters.mean_name)(),
        getattr(gpytorch.means, config.hyperparameters.mean_name)(),
    ]

    if regressor_name in ['Sogpr', 'MultitaskGPR', 'Cokgd']:
        kernel = kernel[0]
        mean = mean[0]

    if regressor_name == 'Sogpr':
        noise_fix = True
    elif regressor_name == 'Cokgj':
        noise_fix = False
    else:
        noise_fix = not aug_type == 'noise'

    param = param_class(
        kernel=kernel,
        mean=mean,
        likelihood=gpytorch.likelihoods.GaussianLikelihood(),
        noise_fix=noise_fix,
        opt_algo=torch.optim.Adam,
        opt_algo_kwargs=dict(lr=0.1),
        verbose_training=False,
        training_iter=100,
    )

    np.random.seed(seed=seed)
    torch.manual_seed(seed=seed)

    fun_class: f3dasm.Function = mfb.functions.find_function(
        function_name)

    fun = fun_class(dimensionality=dimensionality,
                    scale_bounds=bounds, seed=seed, offset=False)

    # Generate GP training data

    if regressor_name == 'Sogpr':
        train_data, scaler = train_data_single_fidelity(
            log=log,
            dimensionality=dimensionality,
            sampler=sampler,
            fun=fun
        )

    else:
        train_data, scaler = train_data_multi_fidelity_noise(
            log=log,
            aug_type=aug_type,
            aug_coeff_lf=aug_coefficient,
            hf_fraction_replaced=hf_fraction_replaced,
            dimensionality=dimensionality,
            sampler=sampler,
            fun=fun
        )

    # Define regressor
    if regressor_name == 'Cokgd':
        param_hf = param_class(
            kernel=kernel,
            mean=mean,
            likelihood=gpytorch.likelihoods.GaussianLikelihood(),
            noise_fix=False,
            opt_algo=torch.optim.Adam,
            opt_algo_kwargs=dict(lr=0.1),
            verbose_training=False,
            training_iter=100,
        )

        regressor_lf = regressor_class(
            train_data=train_data[0],
            parameter=param,
        )
        surrogate_lf = regressor_lf.train()

        regressor = regressor_class(
            train_data=train_data[1],
            parameter=param_hf,
        )
        surrogate = regressor.train()
    else:
        regressor = regressor_class(
            train_data=train_data,
            parameter=param,
        )

        surrogate = regressor.train()

    n_test = 500

    # Make predictions by feeding model through likelihood
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        test_sampler = f3dasm.sampling.SobolSequence(design=design, seed=0)

        test_x = torch.tensor(test_sampler.get_samples(
            numsamples=n_test).get_input_data().values)

        if dimensionality == 1:
            sort_indices = test_x.argsort(axis=0)
            test_x = test_x[sort_indices].squeeze(axis=-1)

        if regressor_name in ['Cokgj', 'MultitaskGPR']:
            test_x_hf = [torch.empty(0, dimensionality), test_x.clone()]
            test_x_lf = [test_x.clone(), torch.empty(0, dimensionality)]

            # Get into evaluation (predictive posterior) mode
            surrogate.model.eval()
            surrogate.model.likelihood.eval()

            observed_pred = surrogate.predict(test_x_hf)
            observed_pred_lf = surrogate.predict(test_x_lf)

            train_x = torch.tensor(train_data[-1].get_input_data().values)
            train_y = torch.tensor(scaler.inverse_transform(
                train_data[-1].get_output_data().values))

            train_x_lf = torch.tensor(train_data[0].get_input_data().values)
            train_y_lf = torch.tensor(scaler.inverse_transform(
                train_data[0].get_output_data().values))

        elif regressor_name == 'Sogpr':
            # Get into evaluation (predictive posterior) mode
            surrogate.model.eval()
            surrogate.model.likelihood.eval()

            observed_pred = surrogate.predict(test_x)
            train_x = torch.tensor(train_data.get_input_data().values)
            train_y = torch.tensor(scaler.inverse_transform(
                train_data.get_output_data().values))

        elif regressor_name == 'Cokgd':
            # Get into evaluation (predictive posterior) mode
            surrogate_lf.model.eval()
            surrogate_lf.model.likelihood.eval()
            # surrogate_hf.model.eval()
            # surrogate_hf.model.likelihood.eval()

            observed_pred_lf = surrogate_lf.predict(test_x)
            # observed_pred_hf = surrogate_hf.predict(test_x)

            rho = 1.  # TODO: estimate

            mean_lf, covar_lf = observed_pred_lf.mean, observed_pred_lf.covariance_matrix
            # mean_hf, covar_hf = observed_pred_hf.mean, observed_pred_hf.covariance_matrix

            train_x_lf = torch.tensor(train_data[0].get_input_data().values)
            train_y_lf = torch.tensor(scaler.inverse_transform(
                train_data[0].get_output_data().values))
            train_x = torch.tensor(train_data[1].get_input_data().values)
            train_y = torch.tensor(scaler.inverse_transform(
                train_data[1].get_output_data().values))

            mean_hf_corrected = rho * mean_lf + \
                torch.matmul(
                    kernel(test_x, train_x).float(),
                    torch.linalg.solve(
                        kernel(train_x, train_x), train_y - rho * train_y_lf[:len(train_x)]).float()
                ).flatten()

            covar_hf_corrected = rho ** 2 * covar_lf + kernel(test_x, test_x).float() + \
                torch.matmul(
                    kernel(test_x, train_x).float(),
                    torch.linalg.solve(kernel(train_x, train_x).evaluate(), kernel(
                        train_x, test_x).evaluate()).float()
            )

            observed_pred = gpytorch.distributions.MultivariateNormal(
                mean=mean_hf_corrected, covariance_matrix=covar_hf_corrected)

    exact_y = fun(test_x.clone())

    if dimensionality == 1 and config.hyperparameters.visualize_gp:
        plot_name = '%s_%s' % (regressor_name, function_name)
        _, axs = plt.subplots(1, 1, num=plot_name)

        surrogate.plot_gpr(
            test_x=test_x.clone().flatten(),
            scaler=scaler,
            exact_y=exact_y,
            observed_pred=observed_pred,
            color='b',
            train_x=train_x,
            train_y=train_y,
            savefig=True,
            axs=axs,
            plot_name=plot_name,
        )

        if regressor_name in ['Cokgj', 'Cokgd']:  # , 'MultitaskGPR']:
            surrogate.plot_gpr(
                test_x=test_x.clone().flatten(),
                scaler=scaler,
                exact_y=None,
                observed_pred=observed_pred_lf,
                color='orange',
                train_x=train_x_lf,
                train_y=train_y_lf,
                savefig=True,
                axs=axs,
                plot_name=plot_name,
            )

    metrics_df = surrogate.gp_metrics(
        scaler=scaler,
        observed_pred=observed_pred,
        exact_y=exact_y.flatten(),
    )

    return metrics_df


def execute(
        design: f3dasm.Design,
        config: Config,
        # log: Any,
        # regressor_name: str,
        # function_name: str,
        # aug_type: str,
        # dimensionality: int,
        # aug_coefficient: float,
        # hf_fraction_replaced: float,
        # trial: int,
):

    trial = design.get('trial')
    dimensionality = design.get('dimensionality')
    regressor_name = design.get('regressor_name')
    aug_type = design.get('aug_type')
    function_name = design.get('function_name')
    aug_coefficient = design.get('aug_coefficient')
    hf_fraction_replaced = design.get('hf_fraction_replaced')

    if config.hyperparameters.seed == -1:
        seed = np.random.randint(low=0, high=1e5)
    else:
        seed = trial

    # log.info("RANDOM SEED = %d" % seed)

    bounds = np.tile([0.0, 1.0], (dimensionality, 1))
    domain = f3dasm.make_nd_continuous_domain(
        bounds=bounds, dimensionality=dimensionality)

    if regressor_name == 'Cokgd':
        regressor_class = getattr(mfb.machinelearning.gpr, 'Sogpr')
        param_class = getattr(mfb.machinelearning.gpr, 'Sogpr_Parameters')
    else:
        regressor_class = getattr(mfb.machinelearning.gpr, regressor_name)
        param_class = getattr(mfb.machinelearning.gpr,
                              regressor_name + '_Parameters')

    sampler_class: f3dasm.Sampler = getattr(
        mfb.sampling, config.hyperparameters.sampler_name)
    sampler = sampler_class(design=domain, seed=seed)

    kernel = [
        gpytorch.kernels.ScaleKernel(
            getattr(gpytorch.kernels, config.hyperparameters.kernel_name)()),
        gpytorch.kernels.ScaleKernel(
            getattr(gpytorch.kernels, config.hyperparameters.kernel_name)()),
    ]

    mean = [
        getattr(gpytorch.means, config.hyperparameters.mean_name)(),
        getattr(gpytorch.means, config.hyperparameters.mean_name)(),
    ]

    if regressor_name in ['Sogpr', 'MultitaskGPR', 'Cokgd']:
        kernel = kernel[0]
        mean = mean[0]

    if regressor_name == 'Sogpr':
        noise_fix = True
    elif regressor_name == 'Cokgj':
        noise_fix = False
    else:
        noise_fix = not aug_type == 'noise'

    param = param_class(
        kernel=kernel,
        mean=mean,
        likelihood=gpytorch.likelihoods.GaussianLikelihood(),
        noise_fix=noise_fix,
        opt_algo=torch.optim.Adam,
        opt_algo_kwargs=dict(lr=0.1),
        verbose_training=False,
        training_iter=100,
    )

    np.random.seed(seed=seed)
    torch.manual_seed(seed=seed)

    fun_class: f3dasm.Function = mfb.functions.find_function(
        function_name)

    fun = fun_class(dimensionality=dimensionality,
                    scale_bounds=bounds, seed=seed, offset=False)

    # Generate GP training data

    if regressor_name == 'Sogpr':
        train_data, scaler = train_data_single_fidelity(
            log=None,
            dimensionality=dimensionality,
            sampler=sampler,
            fun=fun
        )

    else:
        train_data, scaler = train_data_multi_fidelity_noise(
            log=None,
            aug_type=aug_type,
            aug_coeff_lf=aug_coefficient,
            hf_fraction_replaced=hf_fraction_replaced,
            dimensionality=dimensionality,
            sampler=sampler,
            fun=fun
        )

    # Define regressor
    if regressor_name == 'Cokgd':
        param_hf = param_class(
            kernel=kernel,
            mean=mean,
            likelihood=gpytorch.likelihoods.GaussianLikelihood(),
            noise_fix=False,
            opt_algo=torch.optim.Adam,
            opt_algo_kwargs=dict(lr=0.1),
            verbose_training=False,
            training_iter=100,
        )

        regressor_lf = regressor_class(
            train_data=train_data[0],
            parameter=param,
        )
        surrogate_lf = regressor_lf.train()

        regressor = regressor_class(
            train_data=train_data[1],
            parameter=param_hf,
        )
        surrogate = regressor.train()
    else:
        regressor = regressor_class(
            train_data=train_data,
            parameter=param,
        )

        surrogate = regressor.train()

    n_test = 500

    # Make predictions by feeding model through likelihood
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        test_sampler = f3dasm.sampling.SobolSequence(design=domain, seed=0)

        test_x = torch.tensor(test_sampler.get_samples(
            numsamples=n_test).get_input_data().values)

        if dimensionality == 1:
            sort_indices = test_x.argsort(axis=0)
            test_x = test_x[sort_indices].squeeze(axis=-1)

        if regressor_name in ['Cokgj', 'MultitaskGPR']:
            test_x_hf = [torch.empty(0, dimensionality), test_x.clone()]
            test_x_lf = [test_x.clone(), torch.empty(0, dimensionality)]

            # Get into evaluation (predictive posterior) mode
            surrogate.model.eval()
            surrogate.model.likelihood.eval()

            observed_pred = surrogate.predict(test_x_hf)
            observed_pred_lf = surrogate.predict(test_x_lf)

            train_x = torch.tensor(train_data[-1].get_input_data().values)
            train_y = torch.tensor(scaler.inverse_transform(
                train_data[-1].get_output_data().values))

            train_x_lf = torch.tensor(train_data[0].get_input_data().values)
            train_y_lf = torch.tensor(scaler.inverse_transform(
                train_data[0].get_output_data().values))

        elif regressor_name == 'Sogpr':
            # Get into evaluation (predictive posterior) mode
            surrogate.model.eval()
            surrogate.model.likelihood.eval()

            observed_pred = surrogate.predict(test_x)
            train_x = torch.tensor(train_data.get_input_data().values)
            train_y = torch.tensor(scaler.inverse_transform(
                train_data.get_output_data().values))

        elif regressor_name == 'Cokgd':
            # Get into evaluation (predictive posterior) mode
            surrogate_lf.model.eval()
            surrogate_lf.model.likelihood.eval()
            # surrogate_hf.model.eval()
            # surrogate_hf.model.likelihood.eval()

            observed_pred_lf = surrogate_lf.predict(test_x)
            # observed_pred_hf = surrogate_hf.predict(test_x)

            rho = 1.  # TODO: estimate

            mean_lf, covar_lf = observed_pred_lf.mean, observed_pred_lf.covariance_matrix
            # mean_hf, covar_hf = observed_pred_hf.mean, observed_pred_hf.covariance_matrix

            train_x_lf = torch.tensor(train_data[0].get_input_data().values)
            train_y_lf = torch.tensor(scaler.inverse_transform(
                train_data[0].get_output_data().values))
            train_x = torch.tensor(train_data[1].get_input_data().values)
            train_y = torch.tensor(scaler.inverse_transform(
                train_data[1].get_output_data().values))

            mean_hf_corrected = rho * mean_lf + \
                torch.matmul(
                    kernel(test_x, train_x).float(),
                    torch.linalg.solve(
                        kernel(train_x, train_x), train_y - rho * train_y_lf[:len(train_x)]).float()
                ).flatten()

            covar_hf_corrected = rho ** 2 * covar_lf + kernel(test_x, test_x).float() + \
                torch.matmul(
                    kernel(test_x, train_x).float(),
                    torch.linalg.solve(kernel(train_x, train_x).evaluate(), kernel(
                        train_x, test_x).evaluate()).float()
            )

            observed_pred = gpytorch.distributions.MultivariateNormal(
                mean=mean_hf_corrected, covariance_matrix=covar_hf_corrected)

    exact_y = fun(test_x.clone())

    if dimensionality == 1 and config.hyperparameters.visualize_gp:
        plot_name = '%s_%s' % (regressor_name, function_name)
        _, axs = plt.subplots(1, 1, num=plot_name)

        mfb.utils.plot_gpr_legacy(
            test_x=test_x.clone().flatten(),
            scaler=scaler,
            exact_y=exact_y,
            observed_pred=observed_pred,
            color='b',
            train_x=train_x,
            train_y=train_y,
            savefig=True,
            axs=axs,
            plot_name=plot_name,
        )

        if regressor_name in ['Cokgj', 'Cokgd']:  # , 'MultitaskGPR']:
            mfb.utils.plot_gpr_legacy(
                test_x=test_x.clone().flatten(),
                scaler=scaler,
                exact_y=None,
                observed_pred=observed_pred_lf,
                color='orange',
                train_x=train_x_lf,
                train_y=train_y_lf,
                savefig=True,
                axs=axs,
                plot_name=plot_name,
            )

    metrics_df = mfb.utils.gp_metrics(
        scaler=scaler,
        observed_pred=observed_pred,
        exact_y=exact_y.flatten(),
    )

    design.set('r2', metrics_df['2']['R^2_p'])

    return design
