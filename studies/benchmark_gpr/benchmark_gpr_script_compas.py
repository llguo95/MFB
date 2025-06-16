import logging
import os
import time
import gpytorch
from matplotlib import pyplot as plt
# from mfb.utils import plot_mll_legacy
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import f3dasm
import numpy as np
import mfb


def benchmark_gpr_function(
    design: f3dasm.Design,
    verbose_training=False,
    visualize_mll=False,
):
    start = time.time()

    #######################
    # Parameters: level 1 #
    #######################

    # Data-related
    # design
    data_dimensionality = design.get('data_dimensionality')
    data_training_size_lf = design.get('data_training_size_lf')
    data_training_size_hf = design.get('data_training_size_hf')

    # meta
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
    data_group_size = data_dimensionality + 2

    # meta
    # data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))
    data_bounds = np.array(
        [
            [5e-6, 12e-6],
            [20e-6, 37e-6],
            [15., 145.],
            [20., 145.],
        ]
    )

    # Regression-related
    # derivative
    regression_covar_base_class = getattr(
        gpytorch.kernels, regression_covar_base_name
    )

    fix_name_value_list = []
    if regression_noise_fix != 'not_fixed':
        # fix_name_value_list.append(('noise', 1e-6))
        fix_name_value_list.append(('noise', regression_noise_fix))
    if regression_noise_lf_fix:
        fix_name_value_list.append(('noise_lf', 1e-6))
    if regression_outputscale_lf_fix:
        fix_name_value_list.append(('outputscale_lf', 1.))
    if regression_lengthscale_lf_fix:
        fix_name_value_list.append(('lengthscale_lf', .2))
    if regression_noise_hf_fix:
        fix_name_value_list.append(('noise_hf', 1e-6))
    if regression_outputscale_hf_fix != 'not_fixed':
        # fix_name_value_list.append(('outputscale_hf', 1.))
        # fix_name_value_list.append(('outputscale_hf', 0.6931471805599453))
        fix_name_value_list.append(
            ('outputscale_hf', regression_outputscale_hf_fix))
    if regression_lengthscale_hf_fix != 'not_fixed':
        # fix_name_value_list.append(('lengthscale_hf', .2))
        # fix_name_value_list.append(('lengthscale_hf', 0.6931471805599453))
        fix_name_value_list.append(
            ('lengthscale_hf', regression_lengthscale_hf_fix))
    if regression_rho_fix:
        fix_name_value_list.append(('rho', 1.))
    if regression_covar_factor_fix:
        fix_name_value_list.append(('covar_factor', 1.))

    #######################
    # Parameters: level 3 #
    #######################

    # Data-related
    # derivative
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
    regression_class = getattr(mfb.machinelearning.gpr, regression_type)

    if regression_type in ["Cokgj", "Cokgd"]:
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
    if data_dimensionality == 3:
        df_data = pd.read_csv(
            '/home/leoguo/GitHub/COMPAS_simulation/analysis/data/3D/CTE1_11ppm/doe_data.csv', header=[0, 1], index_col=0
        )
    elif data_dimensionality == 4:
        df_data = pd.read_csv(
            '/home/leoguo/GitHub/COMPAS_simulation/analysis/data/4D/doe_data.csv', header=[0, 1], index_col=0
        )
    else:
        return

    # Regression-related
    # derivative
    regression_parameters = regression_parameters_class(
        likelihood=regression_likelihood_class(),
        kernel=regression_covar,
        mean=regression_mean,
        opt_algo=regression_opt_class,
        opt_algo_kwargs=regression_opt_kwargs,
        training_iter=regression_training_iter,
        verbose_training=verbose_training,
    )

    regression_train_data_list = []
    scalers = []
    for fidelity, numsamples in enumerate(
        [data_training_size_lf, data_training_size_hf]
    ):
        res = 20. + 10. * fidelity

        # if data_dimensionality == 3:
        #     input_x = df_data.input[['CTE1', 'CTE2', 'ddx', 'ddy']]
        #     input_x_scaled = ((df_data.input[['CTE1', 'CTE2', 'ddx', 'ddy']] -
        #                       data_bounds[:, 0]) / (data_bounds[:, 1] - data_bounds[:, 0])).values
        # elif data_dimensionality == 4:
        #     input_x = ((df_data.input[['CTE1', 'CTE2', 'ddx', 'ddy']] - np.array(
        #         [.3, 0., 0., 0.])) / np.array([.3, 90., 90., 90.])).values

        if data_dimensionality == 3:
            input_x = df_data.input[['CTE2', 'ddx', 'ddy']].values
            input_x_scaled = (
                input_x - data_bounds[1:, 0]) / (data_bounds[1:, 1] - data_bounds[1:, 0])
        if data_dimensionality == 4:
            input_x = df_data.input[['CTE1', 'CTE2', 'ddx', 'ddy']].values
            input_x_scaled = (
                input_x - data_bounds[:, 0]) / (data_bounds[:, 1] - data_bounds[:, 0])

        input_y = df_data.output.acc_nlcr.values[:, None]

        train_x_scaled, test_x_scaled = input_x_scaled[:-data_group_size *
                                                       8], input_x_scaled[-data_group_size * 8:]
        test_x_scaled = torch.tensor(test_x_scaled).to(torch.float32)

        train_y, test_y = input_y[:-data_group_size *
                                  8], input_y[-data_group_size * 8:]

        # Scaling the output
        scaler = StandardScaler()
        scaler.fit(train_y)
        scalers.append(scaler)

        train_y_scaled = scaler.transform(train_y)

        samples = f3dasm.ExperimentData(design=data_parameter_domain)

        samples.add_numpy_arrays(
            input=train_x_scaled[:data_group_size * numsamples],
            output=train_y_scaled[:data_group_size * numsamples]
        )

        regression_train_data_list.append(samples)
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

    # if visualize_mll:
    #     plot_mll_legacy(model=surrogate.model, train_x=regressor.train_x,
    #                     train_y_scaled=regressor.train_y, regression_type=regression_type)

    if regression_type in ["Cokgj", "MultitaskGPR"]:
        test_x_scaled = [torch.empty(0, data_dimensionality), test_x_scaled]

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = surrogate.predict(
            test_x=test_x_scaled)
    if regression_type == 'Cokgd':
        observed_pred = observed_pred[1]

    df = mfb.utils.gp_metrics(
        scaler=scaler,
        exact_y=test_y.flatten(),
        observed_pred=observed_pred,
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

    for regression_type in [
        'Sogpr',
        # 'MultitaskGPR',
        # 'Cokgj',
    ]:
        for regression_covar_base_name in [
            'RBFKernel',
            'MaternKernel',
            'RQKernel',
        ]:

            design = f3dasm.Design(
                dict_input={
                    'data_dimensionality': 3,
                    'data_training_size_lf': 64,
                    'data_training_size_hf': 32,
                    'regression_seed': 0,
                    'regression_type': regression_type,
                    'regression_covar_base_name': regression_covar_base_name,
                    'regression_noise_fix': 1,
                    'regression_noise_lf_fix': 0,
                    'regression_outputscale_lf_fix': 0,
                    'regression_lengthscale_lf_fix': 0,
                    'regression_noise_hf_fix': 0,
                    'regression_outputscale_hf_fix': 0,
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
                # verbose_training=True,
                # visualize_mll=True,
            )
            logging.info(design.output_data)

    plt.show()
