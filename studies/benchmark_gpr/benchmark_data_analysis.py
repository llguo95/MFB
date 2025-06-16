import logging
import time
import gpytorch
from matplotlib import pyplot as plt
from mfb.utils import plot_mll_legacy
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import f3dasm
import numpy as np
import mfb
import SALib
import seaborn as sns


def benchmark_gpr_function(
    design: f3dasm.Design,
    data_initial_regional: bool = False,
    verbose_training=False,
    visualize_gpr=False,
    visualize_mll=False,
    data_save=False,
):
    start = time.time()

    #######################
    # Parameters: level 1 #
    #######################

    # Data-related
    # design
    # data_aug_coeff = design.get('data_aug_coeff')
    data_provided = design.get('data_provided')
    data_paths = design.get('data_paths')
    data_input_bounds = design.get('data_input_bounds')
    data_dimensionality = design.get('data_dimensionality')
    # data_training_size_lf = design.get('data_training_size_lf')
    # data_training_size_hf = design.get('data_training_size_hf')
    data_training_group_size_lf = design.get('data_training_group_size_lf')
    data_training_group_size_hf = design.get('data_training_group_size_hf')
    data_seed = design.get('data_seed')
    data_sampling_method = design.get('data_sampling_method')
    data_target_corr = design.get('data_target_corr')
    data_Vi_target = design.get('data_Vi_target')

    # meta
    data_test_group_size_hf = 8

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

    if not data_provided:
        # design
        data_aug_type = design.get('data_aug_type')
        data_fun_name = design.get('data_fun_name')

        # meta
        data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))
        regional_data_bounds = np.tile([0.1, 0.3], (data_dimensionality, 1))

        bounds = regional_data_bounds if data_initial_regional else data_bounds
    else:
        data_dimensionality = len(data_input_bounds)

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
    if not data_provided:
        data_fun_class = mfb.functions.find_function(data_fun_name)
        data_fun = data_fun_class(
            dimensionality=data_dimensionality,
            scale_bounds=data_bounds,
            offset=False,
            seed=0,
        )

        if data_fun_name == 'SobolGstar' and data_Vi_target is not None:
            data_fun.set_Vi_target(data_Vi_target)

        X_min, y_min = data_fun.get_global_minimum()

        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=data_bounds,
            dimensionality=data_dimensionality,
        )
    else:
        # To be implemented accordingly
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=data_input_bounds,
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

    test_sampler = None
    if not data_provided:
        test_sampler = mfb.sampling.SaltelliSequence_torch(
            design=data_parameter_domain,
            seed=69420
        )

        test_x = torch.tensor(
            test_sampler.get_samples(
                numgroups=data_test_group_size_hf,
            ).get_input_data().values
        ).to(torch.float32)

        # if regression_type in ["Cokgj", "MultitaskGPR"]:
        test_x_list = [torch.empty(0, data_dimensionality), test_x]
    else:
        # To be implemented accordingly
        pass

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

    ###

    fidelity_functions = []

    if not data_provided:
        for corr in [data_target_corr, 1.]:
            if data_aug_type == 'noise':
                noise_augmentor = mfb.functions.NoiseInterpolator(
                    noise_var=np.sqrt(1 / corr ** 2 - 1)
                )
                fidelity_function = mfb.functions.NoisyBaseFun(
                    seed=data_seed,
                    base_fun=data_fun,
                    dimensionality=data_dimensionality,
                    noise_augmentor=noise_augmentor,
                )
            # else:
            #     scale_augmentor = mfb.functions.Scale(
            #         scale_factor=mfb.functions.fidelity_augmentors.scale_factor, aug_coeff=...,
            #     )
            #     fidelity_function = mfb.functions.BiasedBaseFun(
            #         seed=data_seed,
            #         base_fun=data_fun,
            #         dimensionality=data_dimensionality,
            #         scale_augmentor=scale_augmentor,
            #     )
            fidelity_functions.append(fidelity_function)
    else:
        # To be implemented accordingly
        pass

    regression_train_data_list = []
    scalers = []
    if not data_provided:
        for fidelity, (fidelity_function, numgroups, corr) in enumerate(zip(
            fidelity_functions,
            [data_training_group_size_lf, data_training_group_size_hf],
            [data_target_corr, 1.]
            # [data_training_size_lf, data_training_size_hf]
        )):
            train_sampler = mfb.sampling.SaltelliSequence_torch(
                design=data_parameter_domain,
                seed=data_seed,
            )

            scaled_samples = train_sampler.get_samples(
                numgroups=numgroups,
            )

            # _, saltelli_sequence, _, _ = mfb.sampling.generate_qr_ssadoe(
            #     N=numsamples, D=data_dimensionality, return_sobol=True, seed=data_seed,
            # )

            train_x_scaled = scaled_samples.get_input_data().values

            train_x = train_x_scaled * \
                (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

            train_y = fidelity_function(train_x)

            # # Scaling the output
            # scaler = StandardScaler()
            # scaler.fit(train_y)
            # scalers.append(scaler)

            train_y_scaled = (train_y - np.mean(train_y)) / np.std(train_y)

            scaled_samples.add_output(train_y_scaled)

            if data_save:
                unscaled_samples = f3dasm.ExperimentData(
                    design=data_parameter_domain
                )
                unscaled_samples.add_numpy_arrays(
                    input=train_x, output=train_y
                )
                unscaled_samples.data.data.to_csv(
                    '/home/leoguo/GitHub/MFB/studies/_datasets/%dD/%s_seed%d_%.1fcorr_N%d.csv' % (
                        data_dimensionality, data_fun_name, data_seed, corr, numgroups *
                        (data_dimensionality + 2)
                    )
                )

            regression_train_data_list.append(scaled_samples)

            ########################
            # Sensitivity analysis #
            ########################

            sp = SALib.ProblemSpec({
                'names': ['$x_%d$' % i for i in range(data_dimensionality)],
                'bounds': bounds,
                'outputs': ['y']
            })

            sp.set_samples(train_x)
            sp.set_results(train_y_scaled.flatten())

            sp.analyze_sobol(calc_second_order=False)
            print(sp)

            if hasattr(fidelity_function.base_fun, 'S1'):
                S1_analytical = fidelity_function.base_fun.S1
                ST_analytical = fidelity_function.base_fun.ST

                S1AE = np.mean(np.abs(S1_analytical - sp.analysis['S1']))
                STAE = np.mean(np.abs(ST_analytical - sp.analysis['ST']))

                print('S1 average error', S1AE)
                print('ST average error', STAE)

            axes = sp.plot()
            plt.tight_layout()

            ##########################
            # Design space reduction #
            ##########################

            min_S1_dimension = sp.analysis['S1'].argmin()

            fixed_coordinate = train_x_scaled[np.argmax(
                train_y_scaled)][min_S1_dimension]

            bounds_reduced = data_bounds[range(
                len(bounds)) != min_S1_dimension]

            data_parameter_domain_reduced = f3dasm.make_nd_continuous_domain(
                bounds=bounds_reduced,
                dimensionality=data_dimensionality - 1,
            )

            train_sampler_reduced = mfb.sampling.SaltelliSequence_torch(
                design=data_parameter_domain_reduced,
                seed=data_seed,
            )

            scaled_samples_reduced = train_sampler_reduced.get_samples(
                numgroups=numgroups)

            train_x_scaled_reduced = scaled_samples_reduced.get_input_data().values

            train_x_scaled_fixed_coord = np.insert(
                train_x_scaled_reduced,
                min_S1_dimension,
                fixed_coordinate, axis=1
            )

            train_x_fixed_coord = train_x_scaled_fixed_coord * \
                (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]

            train_y_fixed_coord = fidelity_function(train_x_fixed_coord)
            train_y_scaled_fixed_coord = (
                train_y_fixed_coord - np.mean(train_y_fixed_coord)) / np.std(train_y_fixed_coord)

            scaled_samples_reduced.add_output(train_y_scaled_fixed_coord)

            if data_save:
                unscaled_samples_reduced = f3dasm.ExperimentData(
                    design=data_parameter_domain
                )
                unscaled_samples_reduced.add_numpy_arrays(
                    input=train_x_fixed_coord, output=train_y_fixed_coord
                )
                unscaled_samples_reduced.data.data.to_csv(
                    '/home/leoguo/GitHub/MFB/studies/_datasets/%dD/%s_seed%d_%.1fcorr_N%d_reduced.csv' % (
                        data_dimensionality, data_fun_name, data_seed, corr, numgroups *
                        (data_dimensionality + 1)
                    )
                )

    else:
        # To be implemented accordingly
        test_x_list = []
        for _, data_path in enumerate(data_paths):

            if data_path is None:
                test_x_list.append(None)
                regression_train_data_list.append(None)
                continue

            data_df = pd.read_csv(data_path, header=[0, 1], index_col=0)

            data_test_size = max(data_dimensionality + 2, int(len(data_df) * .1 -
                                 len(data_df) * .1 % (data_dimensionality + 2)))

            train_x, test_x = data_df.input.values[:-
                                                   data_test_size], data_df.input.values[-data_test_size:]

            train_y, test_y = data_df.output.values[:-
                                                    data_test_size], data_df.output.values[-data_test_size:]

            train_x_scaled, test_x_scaled = [(x - data_input_bounds[:, 0]) / (
                data_input_bounds[:, 1]-data_input_bounds[:, 0]) for x in [train_x, test_x]]

            test_x_list.append(torch.tensor(test_x_scaled).to(torch.float32))

            train_y_scaled = (train_y - np.mean(train_y)) / np.std(train_y)
            test_y_scaled = (test_y - np.mean(test_y)) / np.std(test_y)

            sp = SALib.ProblemSpec({
                'names': ['$x_%d$' % i for i in range(data_dimensionality)],
                'bounds': data_input_bounds,
                'outputs': ['y']
            })

            sp.set_samples(train_x)
            sp.set_results(train_y.flatten())

            sp.analyze_sobol(calc_second_order=False)
            ST_df, S1_df = sp.to_df()
            # ST_df.to_csv('ST.csv')
            # S1_df.to_csv('S1.csv')
            # print(sp)

            axes = sp.plot()
            plt.tight_layout()

            samples = f3dasm.ExperimentData(design=data_parameter_domain)
            samples.add_numpy_arrays(
                input=train_x_scaled, output=train_y_scaled)

            regression_train_data_list.append(samples)
        pass

    if regression_type == "Sogpr":
        regression_train_data = regression_train_data_list[1]
        test_x = test_x_list[1]
    else:
        regression_train_data = regression_train_data_list
        test_x = test_x_list

    # n = min(*[len(data) for data in regression_train_data])

    # if (regression_train_data[0].get_input_data()[:n].values == regression_train_data[1].get_input_data()[:n].values).all():
    #     fig, ax = plt.subplots(nrows=1, ncols=1)
    #     ax.scatter(regression_train_data[1].get_output_data()[:n].values,
    #                regression_train_data[0].get_output_data()[:n].values)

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

    #########################
    # Surrogate sensitivity #
    #########################

    # _, saltelli_sequence_test, _, _ = mfb.sampling.generate_qr_ssadoe(
    #     N=5, D=data_dimensionality, return_sobol=True, seed=999888,
    # )

    # observed_pred_test = surrogate.predict(
    #     torch.tensor(saltelli_sequence_test).to(torch.float32))

    # test_y_scaled = observed_pred_test.mean.numpy()

    # sp.set_samples(saltelli_sequence_test)
    # sp.set_results(test_y_scaled)
    # sp.analyze_sobol(calc_second_order=False)
    # S1AE_surrogate = np.mean(np.abs(S1_analytical - sp.analysis['S1']))
    # STAE_surrogate = np.mean(np.abs(ST_analytical - sp.analysis['ST']))

    if visualize_mll:
        plot_mll_legacy(model=surrogate.model, train_x=regressor.train_x,
                        train_y_scaled=regressor.train_y, regression_type=regression_type)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = surrogate.predict(test_x=test_x)
    if regression_type == 'Cokgd':
        observed_pred = observed_pred[1]

    if not data_provided:
        if regression_type in ['Cokgj', 'MultitaskGPR']:
            exact_y = data_fun(test_x[1])
        else:
            exact_y = data_fun(test_x)

        exact_y = (exact_y - np.mean(exact_y)) / np.std(exact_y)
    else:
        exact_y = test_y_scaled

    if visualize_gpr:

        lcb1, ucb1 = observed_pred.confidence_region()

        test_x_grid = test_x[1] if regression_type != 'Sogpr' else test_x

        test_x_sorted, indices = torch.sort(test_x_grid, axis=0)
        mean_high_sorted = observed_pred.mean[indices]

        fig, ax = plt.subplots(nrows=1, ncols=1,)
        ax.plot(test_x_sorted,
                exact_y[indices].flatten(), 'k--', label='$f_1$')
        p1 = ax.plot(test_x_sorted, scalers[1].inverse_transform(
            mean_high_sorted), label='HF')
        c1 = p1[0].get_color()
        ax.fill_between(
            test_x_sorted.flatten(),
            scalers[1].inverse_transform(lcb1[indices]).flatten(),
            scalers[1].inverse_transform(ucb1[indices]).flatten(),
            color=c1,
            alpha=.25
        )

        if regression_type != 'Sogpr':
            test_x_low = [test_x[1], test_x[0]]
            observed_pred_low = surrogate.predict(test_x=test_x_low)
            lcb0, ucb0 = observed_pred_low.confidence_region()
            p0 = ax.plot(test_x_sorted, scalers[0].inverse_transform(
                observed_pred_low.mean[indices]), label='LF')
            c0 = p0[0].get_color()

            ax.fill_between(
                test_x_sorted.flatten(),
                scalers[0].inverse_transform(lcb0[indices]).flatten(),
                scalers[0].inverse_transform(ucb0[indices]).flatten(),
                color=c0,
                alpha=.25
            )

            ax.scatter(
                regression_train_data[1].get_input_data(),
                scalers[1].inverse_transform(
                    regression_train_data[1].get_output_data()),
                c=c1,
                marker='*',
            )

            ax.scatter(
                regression_train_data[0].get_input_data(),
                scalers[0].inverse_transform(
                    regression_train_data[0].get_output_data()),
                c=p0[0].get_color(),
                marker='*',
            )

        else:
            ax.scatter(
                regression_train_data.get_input_data(),
                scalers[1].inverse_transform(
                    regression_train_data.get_output_data()),
                c=c1,
                marker='*',
            )

        ax.grid()
        ax.legend()
        fig.tight_layout()

        # if regression_type == 'Sogpr':
        #     scalers = scalers[1]

        # mfb.utils.plot_iteration(
        #     function=data_fun,
        #     train_data=regression_train_data,
        #     surrogate=surrogate,
        #     scaler=scalers,
        #     scale_training_data=True,
        #     regression_type=regression_type,
        #     data_aug_coeff=hf_aug_coeff,
        # )

    df = mfb.utils.gp_metrics(
        # scaler=None if data_provided else scaler,
        scaler=None,
        exact_y=exact_y.flatten(),
        observed_pred=observed_pred,
    )

    if regression_type != 'Sogpr':
        y_lf = regression_train_data[0].get_output_data().values
        y_hf = regression_train_data[1].get_output_data().values

        n_min = min(len(y_lf), len(y_hf))

        if (regression_train_data[0].get_input_data()[:n_min].values == regression_train_data[1].get_input_data()[:n_min].values).all():
            fidelity_corrcoeff = np.corrcoef(
                y_lf[:n_min].flatten(), y_hf[:n_min].flatten())

            design.set('fidelity_corrcoeff', fidelity_corrcoeff[0, 1])
        else:
            design.set('fidelity_corrcoeff', 0.)
    else:
        design.set('fidelity_corrcoeff', 1.)

    design.set('mse', df['2']['mean p-error'])
    design.set('r2', df['2']['R^2_p'])
    # design.set('S1AE', S1AE)
    # design.set('S1AE_surrogate', S1AE_surrogate)
    # design.set('STAE', STAE)
    # design.set('STAE_surrogate', STAE_surrogate)

    end = time.time()
    logging.info("job %d execution time: %f" %
                 (design.job_number, end - start))

    #################
    # Visualization #
    #################

    for fidelity, data in enumerate(regression_train_data_list):
        g = sns.PairGrid(
            data.data.data, x_vars=data.data.data.columns, y_vars=data.data.data.columns[-1:])
        g.map_offdiag(sns.scatterplot)
        g.map_diag(sns.histplot)
        g.axes

        if data_dimensionality == 2:
            if fidelity == 0:
                fig = plt.figure()
                ax = fig.add_subplot(projection='3d')

            if data_provided:
                ax.plot_trisurf(
                    data.get_input_data().values[:, 0].flatten(),
                    data.get_input_data().values[:, 1].flatten(),
                    data.get_output_data().values.flatten(),
                    cmap=plt.cm.Spectral
                )
            else:
                fun = fidelity_functions[fidelity]

                grid_sampler = mfb.sampling.Grid(
                    design=data_parameter_domain
                )
                grid_samples = grid_sampler.get_samples(numsamples=50 * 50)
                grid = grid_samples.get_input_data().values.reshape((50, 50, 2)).T

                if fidelity == 0:
                    pass
                    # ax.scatter(
                    #     *grid,
                    #     fun(grid_samples).reshape(grid[0].shape).T,
                    #     alpha=.15
                    # )
                if fidelity == 1:
                    ax.plot_surface(
                        *grid,
                        fun(grid_samples).reshape(grid[0].shape).T,
                        cmap=plt.cm.Spectral
                    )
                    ax.scatter(X_min[0, 0], X_min[0, 1], y_min)

    return design


if __name__ == "__main__":

    data_seed = 0

    # data_paths = [
    #     '/home/leoguo/GitHub/MFB/studies/_datasets/8D/saltelli/Borehole_seed0_N800_1.0corr_0.2cost.csv',
    #     '/home/leoguo/GitHub/MFB/studies/_datasets/8D/saltelli/Borehole_seed0_N320.csv',
    # ]
    # data_paths = [
    #     None,
    #     '/home/leoguo/GitHub/MFB/studies/_datasets/8D/saltelli/Borehole_seed0_N640.csv',
    # ]
    # data_input_bounds = np.array([
    #     [.05, .15],  # r_w
    #     [100., 50000.],  # r
    #     [63070, 115600.],  # T_u
    #     [990., 1110.],  # H_u
    #     [63.1, 116.],  # T_l
    #     [700., 820.],  # H_l
    #     [1120., 1680.],  # L
    #     [9855., 12045.],  # K_w, also [1500., 15000.] is used
    #     # [1500., 15000.],  # K_w, also [9855., 12045.] is used
    # ])

    data_paths = [
        '/home/leoguo/GitHub/MFB/studies/_datasets/2D/SobolGstar_seed0_0.9corr_N512.csv',
        '/home/leoguo/GitHub/MFB/studies/_datasets/2D/SobolGstar_seed0_1.0corr_N512.csv',
    ]

    data_input_bounds = np.tile([0.0, 1.0], (2, 1))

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

    # data_Si_target = None
    # data_table = []

    for regression_type in [
        'Sogpr',
        # 'MultitaskGPR',
        # 'Cokgj',
    ]:
        for regression_covar_base_name in [
            # 'RBFKernel',
            'MaternKernel',
            # 'RQKernel',
        ]:

            design = f3dasm.Design(
                dict_input={
                    'data_provided': False,
                    'data_paths': data_paths,
                    'data_input_bounds': data_input_bounds,
                    'data_dimensionality': data_dimensionality,
                    'data_fun_name': 'SobolGstar',
                    'data_aug_type': 'noise',
                    # 'data_aug_coeff': 0.8,
                    'data_training_group_size_lf': 128,
                    'data_training_group_size_hf': 128,
                    'data_seed': data_seed,
                    'data_sampling_method': 'Saltelli',
                    'data_target_corr': .9,
                    'data_Vi_target': data_Vi_target,
                    'regression_seed': 0,
                    'regression_type': regression_type,
                    'regression_covar_base_name': regression_covar_base_name,
                    'regression_noise_fix': 0,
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
                # data_initial_regional=True,
                # hf_aug_coeff=.65,
                # verbose_training=True,
                # visualize_gpr=True,
                # visualize_mll=True,
                data_save=True,
            )

            # data_row = np.array([
            #     data_training_group_size_hf,
            # ] + [design.output_data[key]
            #      for key in ['mse', 'S1AE', 'STAE', 'S1AE_surrogate', 'STAE_surrogate']])
            # data_table.append(data_row)

            logging.info(design.output_data)

        # df = pd.DataFrame(
        #     data=data_table,
        #     columns=['data_group_size', 'mse', 'S1AE',
        #              'STAE', 'S1AE_surrogate', 'STAE_surrogate'],
        # )
        # df.to_csv('/home/leoguo/GitHub/MFB/studies/benchmark_gpr/_data_mse_SxAE/seed%d/%dD.csv' %
        #           (data_seed, design.input_data['data_dimensionality']))

    plt.show()
