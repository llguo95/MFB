import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import mfb
import itertools
import yaml


def build_history_curve(
    doe_data_curve,
    data_fun_name,
    data_aug_coeff,
    data_initial_doe_size_hf,
    data_initial_doe_size_lf,
    regression_type,
    regression_covar_base_name,
    regression_gp_initialization,
    optimization_lf_cost,
    optimization_hyperparameter_selection,
    optimization_acquisition_type,
    optimization_input_distance_threshold,
    optimization_input_distance_threshold_lf,
    optimization_budget,
    optimization_gpi_r2_threshold,
    optimization_gpi_n_check_factor,
    optimization_acq_fidelity_terms,
    optimization_fidelity_selection_control,
    optimization_fidelity_selection_adaptive,
    ax,
    random_search=False,
    c_min_stats_dict=None,
    y_axis='objective',
    **kwargs,
):

    optimization_history_input_values_list = []
    c_min_output_values_list = []
    acquisition_history_values_list = []
    r2_history_values_list = []

    cost_grid = np.linspace(
        0, optimization_budget, optimization_budget + 1)

    for data_seed in doe_data_input_unique['data_seed']:

        doe_data_seed = doe_data_curve[
            (doe_data_curve.input.data_seed == data_seed)
        ]

        if len(doe_data_seed) == 0 and not random_search:
            continue

        if random_search:
            optimization_history = pd.read_csv(
                sobol_path + '/%dD/%s_seed%d.csv' % (data_dimensionality, data_fun_name, data_seed), header=[0, 1], index_col=0,
            )
        else:
            optimization_history = pd.read_csv(
                experiment_path +
                '/optimization_histories/optimization_history_%d.csv' % doe_data_seed.index[
                    0], header=[0, 1], index_col=0,
            )

        c_min_output_values_list = compile_cmins(
            data_initial_doe_size_hf,
            data_initial_doe_size_lf,
            regression_type,
            optimization_lf_cost,
            optimization_budget,
            random_search,
            optimization_history_input_values_list,
            c_min_output_values_list,
            cost_grid,
            optimization_history
        )

        if y_axis == 'score':
            r2_history = pd.read_csv(
                experiment_path +
                '/r2_histories/r2_history_%d.csv' % doe_data_seed.index[0], index_col=0
            )
            r2_history_values_list.append(
                1 - r2_history.r2.values
            )

        if optimization_acquisition_type == 'adaptive':
            acquisition_history = pd.read_csv(
                experiment_path +
                '/acquisition_histories/acquisition_history_%d.csv' % doe_data_seed.index[
                    0], index_col=0
            )
            acquisition_history_values_list.append(
                acquisition_history.values
            )

    label = build_label(
        regression_type,
        regression_covar_base_name,
        regression_gp_initialization,
        optimization_hyperparameter_selection,
        optimization_acquisition_type,
        optimization_input_distance_threshold,
        optimization_acq_fidelity_terms,
        optimization_fidelity_selection_control,
        optimization_fidelity_selection_adaptive,
        random_search
    )

    # if random_search:
    #     color = 'magenta'
    # # elif regression_type == 'Sogpr' or not regression_gp_initialization and not optimization_acquisition_type == 'adaptive':
    # if not regression_gp_initialization and not optimization_acquisition_type == 'adaptive':
    # if regression_type == 'Sogpr':
    if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table']:
        if 'BO(' in label:
            color = 'k'
        else:
            color = None
    else:
        color = None

    # if regression_type != 'Sogpr':
    #     cost_grid += data_initial_doe_size_lf * optimization_lf_cost

    build_curve(
        ax,
        y_axis,
        c_min_output_values_list,
        r2_history_values_list,
        cost_grid, label,
        color,
        c_min_stats_dict,
    )

    return c_min_stats_dict


def build_curve(
    ax,
    y_axis,
    c_min_output_values_list,
    r2_history_values_list,
    cost_grid,
    label,
    color,
    c_min_stats_dict,
):
    if y_axis == 'objective':
        c_min_q0 = np.quantile(c_min_output_values_list, q=0., axis=0)
        c_min_q1 = np.quantile(c_min_output_values_list, q=.25, axis=0)
        c_min_median = np.median(c_min_output_values_list, axis=0)
        c_min_q3 = np.quantile(c_min_output_values_list, q=.75, axis=0)
        c_min_q4 = np.quantile(c_min_output_values_list, q=1., axis=0)

        c_min_stats_dict[label] = (
            c_min_q0, c_min_q1, c_min_median, c_min_q3, c_min_q4)

        p = ax.plot(cost_grid, c_min_median, label=label, color=color,)
        color = p[0].get_color()

        ax.plot(cost_grid, c_min_q0, color=color,
                linestyle='dotted', alpha=.25)
        ax.plot(cost_grid, c_min_q1, color=color, linestyle='--', alpha=.5)
        ax.plot(cost_grid, c_min_q3, color=color, linestyle='--', alpha=.5)
        ax.plot(cost_grid, c_min_q4, color=color,
                linestyle='dotted', alpha=.25)

        ax.fill_between(cost_grid, c_min_q1, c_min_q3, color=color, alpha=.2,)

        ax.set_ylabel('Best objective')

    elif y_axis == 'score':
        r2_q1 = np.quantile(r2_history_values_list, q=.25, axis=0)
        r2_median = np.median(r2_history_values_list, axis=0)
        r2_q3 = np.quantile(r2_history_values_list, q=.75, axis=0)

        p = ax.plot(cost_grid, r2_median, label=label,)
        color = p[0].get_color()

        ax.plot(cost_grid, r2_q1, color=color, linestyle='--', alpha=.5)
        ax.plot(cost_grid, r2_q3, color=color, linestyle='--', alpha=.5)

        ax.fill_between(cost_grid, r2_q1, r2_q3, color=color, alpha=.2,)

        ax.set_ylabel('Rel. MSE')


def build_label(
    regression_type, regression_covar_base_name,
    regression_gp_initialization,
    optimization_hyperparameter_selection,
    optimization_acquisition_type,
    optimization_input_distance_threshold,
    optimization_acq_fidelity_terms,
    optimization_fidelity_selection_control,
    optimization_fidelity_selection_adaptive,
    random_search,
):

    label_exclusion_list = []
    if plot_scenario in ['mfacq_terms_comparison']:
        label_exclusion_list = [
            'optimization_fidelity_selection_control',
            'optimization_fidelity_selection_adaptive',
        ]
    elif plot_scenario in ['mfacq_fid_selection_comparison']:
        label_exclusion_list = [
            'optimization_acq_fidelity_terms',
        ]
    elif plot_scenario in ['sfbo_vs_sobol', 'mfbo_vs_sobol', 'sfbo_vs_mfbo', 'sfbo_vs_adaptive_figure',
                           'sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_figure', 'mfbo_vs_adaptive_table']:
        label_exclusion_list = [
            'optimization_acq_fidelity_terms',
            'optimization_fidelity_selection_control',
            'optimization_fidelity_selection_adaptive',
        ]

    if random_search:
        label = 'Sobol\' search'
    else:
        if regression_gp_initialization:
            if optimization_acquisition_type == 'adaptive':
                if optimization_input_distance_threshold == 'no_threshold':
                    label = 'BO-GPi-Ada('
                else:
                    label = 'BO-GPi-iAda('
            else:
                label = 'BO-GPi('
        else:
            if optimization_acquisition_type == 'adaptive':
                if optimization_input_distance_threshold == 'no_threshold':
                    label = 'BO-Ada('
                else:
                    label = 'BO-iAda('
            else:
                label = 'BO('

        if regression_type != 'Sogpr':
            label = name[regression_type] + label

        if optimization_acquisition_type != 'adaptive' and 'optimization_acquisition_type' not in label_exclusion_list:
            label += '$\\alpha_{\\mathrm{%s}}$' % name[optimization_acquisition_type]

        if optimization_hyperparameter_selection == 'multinomial':
            label += '$\mathrm{Sel}_{\mathrm{Cat}}$'
        elif optimization_hyperparameter_selection == 'random':
            label += '$\mathrm{Sel}_{U}$'

        if regression_gp_initialization:
            pass
        elif 'regression_covar_base_name' not in label_exclusion_list:
            label += ', $\kappa_{\\mathrm{%s}}$' % name[regression_covar_base_name]

        if 'optimization_acq_fidelity_terms' not in label_exclusion_list:
            label += ', %s' % optimization_acq_fidelity_terms

        if 'optimization_fidelity_selection_control' not in label_exclusion_list and optimization_fidelity_selection_control:
            if 'optimization_fidelity_selection_adaptive' not in label_exclusion_list and optimization_fidelity_selection_adaptive:
                label += ', fid-$\mathrm{Sel}_{\mathrm{Cat}}$'
            else:
                label += ', fid-$\mathrm{Sel}_{U}$'

        label += ')'

    return label


def compile_cmins(
    data_initial_doe_size_hf,
    data_initial_doe_size_lf,
    regression_type,
    optimization_lf_cost,
    optimization_budget,
    random_search,
    optimization_history_input_values_list,
    c_min_output_values_list,
    cost_grid,
    optimization_history
):

    if regression_type == 'Sogpr' or random_search:
        optimization_history_input_values_list.append(
            optimization_history.input.values
        )

        data_initial_doe_size = data_initial_doe_size_hf

        c_min_output_values = np.minimum.accumulate(
            optimization_history.output.values.flatten(
            )[data_initial_doe_size - 1:]
        )

        # if regression_type != 'Sogpr':
        if random_search:
            c_min_output_values = c_min_output_values[:optimization_budget + 1]

        if len(c_min_output_values) == optimization_budget + 1:
            c_min_output_values_list.append(
                c_min_output_values - fun_min
            )
        else:
            print('INHOMOGENEOUS PART')

    else:
        optimization_history_input_values_list.append(
            optimization_history.input.values[:, 1:]
        )

        data_initial_doe_size = data_initial_doe_size_hf + data_initial_doe_size_lf

        optimization_history_progress = np.minimum.accumulate(
            optimization_history[data_initial_doe_size - 1:].loc[optimization_history.input.fidelity == 1.].output.values.flatten(
            )
        )

        optimization_cost_progress = np.cumsum(
            (1 - optimization_lf_cost) *
            optimization_history.input.fidelity[data_initial_doe_size - 1:] +
            optimization_lf_cost
        )[optimization_history.input.fidelity == 1.].values - 1

        optimization_history_output_grid = np.interp(
            x=cost_grid, xp=optimization_cost_progress, fp=optimization_history_progress
        )

        c_min_output_values_list.append(
            optimization_history_output_grid - fun_min
        )

    return c_min_output_values_list


def build_history_figure(
    doe_data_fig,
    data_initial_doe_size_hf=32,
    optimization_lf_cost=0.25,
    y_axis='objective',
    random_search=False,
    **kwargs,
):

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    # if y_axis == 'objective':
    ax.set_yscale('log')
    if 'mfbo' in plot_scenario or 'mfacq' in plot_scenario:
        ax.set_title(
            '$f$ = %s-%dD\n$\mathbf{N}$ = (%d, %d), c(1) = %.2f' %
            (data_fun_name, data_dimensionality, data_initial_doe_size_lf,
             data_initial_doe_size_hf, optimization_lf_cost),
            fontsize=10
        )
    else:
        ax.set_title(
            '$f$ = %s-%dD, $N$ = %d' %
            (data_fun_name, data_dimensionality, data_initial_doe_size_hf)
        )
    if 'sfbo' in plot_scenario:
        ax.set_xlabel('Iteration')
    else:
        ax.set_xlabel('Expended budget')

    n_check_plotted = False
    random_plotted = False
    c_min_stats_dict = {}
    n_curves = 0

    for curve_i, curve_parameter_config in enumerate(itertools.product(*curve_parameter_lists)):

        if plot_scenario == 'sfbo_vs_mfbo':
            (
                regression_covar_base_name,
                regression_gp_initialization,
                optimization_hyperparameter_selection,
                optimization_acquisition_type,
                optimization_input_distance_threshold,
                optimization_input_distance_threshold_lf,
                optimization_budget,
                optimization_gpi_r2_threshold,
                optimization_gpi_n_check_factor,
                optimization_acq_fidelity_terms,
                optimization_fidelity_selection_control,
                optimization_fidelity_selection_adaptive,
                data_aug_coeff,
                data_initial_doe_size_hf,
                regression_type,
                optimization_lf_cost,
            ) = curve_parameter_config
        else:
            (
                regression_covar_base_name,
                regression_gp_initialization,
                optimization_hyperparameter_selection,
                optimization_acquisition_type,
                optimization_input_distance_threshold,
                optimization_input_distance_threshold_lf,
                optimization_budget,
                optimization_gpi_r2_threshold,
                optimization_gpi_n_check_factor,
                optimization_acq_fidelity_terms,
                optimization_fidelity_selection_control,
                optimization_fidelity_selection_adaptive,
            ) = curve_parameter_config

        curve_parameter_dict = dict(
            zip(curve_parameter_names, curve_parameter_config))

        #############
        # Filtering #
        #############

        if not all(curve_parameter_dict[key] in val for key, val in filters[plot_scenario]['curve_parameters'].items()):
            continue

        if plot_scenario in ['sfbo_vs_sobol', 'mfbo_vs_sobol']:
            if optimization_acquisition_type == 'UpperConfidenceBound' and regression_covar_base_name != 'MaternKernel':
                continue
            if optimization_acquisition_type == 'LogExpectedImprovement' and regression_covar_base_name != 'RBFKernel':
                continue
            if optimization_acquisition_type == 'LogProbabilityOfImprovement' and regression_covar_base_name != 'RQKernel':
                continue

        if plot_scenario in ['mfacq_fid_selection_comparison']:
            if not (optimization_acquisition_type == 'LogExpectedImprovement' and regression_covar_base_name == 'MaternKernel'):
                continue

        if plot_scenario in ['sfbo_vs_adaptive_figure', 'mfbo_vs_adaptive_figure']:
            if regression_gp_initialization and optimization_acquisition_type == 'adaptive' and optimization_input_distance_threshold != 'no_threshold':
                if plot_scenario == 'sfbo_vs_adaptive_figure':
                    regression_covar_base_name = 'RBFKernel'
                else:
                    regression_covar_base_name = 'MaternKernel'
            elif not (optimization_acquisition_type == 'LogExpectedImprovement' and regression_covar_base_name == 'MaternKernel'):
                continue

        # if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table']:
        #     if (regression_gp_initialization or optimization_acquisition_type == 'adaptive'):
        #         if (regression_gp_initialization and optimization_acquisition_type == 'adaptive'):
        #             pass
        #         elif (optimization_acquisition_type == 'LogExpectedImprovement' or regression_covar_base_name == 'MaternKernel'):
        #             pass
        #         else:
        #             continue

            # if (regression_gp_initialization and optimization_acquisition_type == 'UpperConfidenceBound'):
            #     continue

        if plot_scenario == 'sfbo_vs_mfbo':
            if regression_type == 'Sogpr' and data_initial_doe_size_hf != 64:
                continue

        if regression_gp_initialization and not n_check_plotted and 'mf' not in plot_scenario:
            n_check_plotted = True
            init_train_size = data_initial_doe_size_hf * 0.8
            x_gp_init = np.floor(
                init_train_size * (optimization_gpi_n_check_factor ** np.arange(6) - 1))
            x_gp_init = x_gp_init[x_gp_init <= optimization_budget]
            for x in x_gp_init:
                ax.axvline(x=x, linestyle='--', color='k', alpha=.25)

        doe_data_curve = doe_data_fig[
            (doe_data_fig.input.regression_covar_base_name == regression_covar_base_name) &
            (doe_data_fig.input.regression_gp_initialization == regression_gp_initialization) &
            (doe_data_fig.input.optimization_acquisition_type == optimization_acquisition_type) &
            (doe_data_fig.input.optimization_hyperparameter_selection == optimization_hyperparameter_selection) &
            (doe_data_fig.input.optimization_input_distance_threshold == optimization_input_distance_threshold) &
            (doe_data_fig.input.optimization_input_distance_threshold_lf == optimization_input_distance_threshold_lf) &
            (doe_data_fig.input.optimization_budget == optimization_budget) &
            (doe_data_fig.input.optimization_gpi_r2_threshold == optimization_gpi_r2_threshold) &
            (doe_data_fig.input.optimization_gpi_n_check_factor == optimization_gpi_n_check_factor) &
            (doe_data_fig.input.optimization_acq_fidelity_terms == optimization_acq_fidelity_terms) &
            (doe_data_fig.input.optimization_fidelity_selection_control == optimization_fidelity_selection_control) &
            (doe_data_fig.input.optimization_fidelity_selection_adaptive ==
             optimization_fidelity_selection_adaptive)
        ]

        if plot_scenario == 'sfbo_vs_mfbo':
            doe_data_curve = doe_data_curve[
                (doe_data_curve.input.data_aug_coeff == data_aug_coeff) &
                (doe_data_curve.input.data_initial_doe_size_hf ==
                 data_initial_doe_size_hf) &
                (doe_data_curve.input.regression_type == regression_type) &
                (doe_data_curve.input.optimization_lf_cost == optimization_lf_cost)
            ]

        if len(doe_data_curve) != 0:
            n_curves += 1

            # print(n_curves)
            # if n_curves > 5:
            #     break

            if random_search and y_axis == 'objective' and not random_plotted:
                print()
                print('Sobol')
                random_plotted = True

                c_min_stats_dict = build_history_curve(
                    doe_data_curve=doe_data_curve,
                    **fig_parameter_dict,
                    **curve_parameter_dict,
                    c_min_stats_dict={},
                    ax=ax,
                    y_axis=y_axis,
                    random_search=random_search,
                )

            print()
            for key in curve_parameter_dict:
                print(key, ':', curve_parameter_dict[key])

            c_min_stats_dict = build_history_curve(
                doe_data_curve=doe_data_curve,
                **fig_parameter_dict,
                **curve_parameter_dict,
                c_min_stats_dict=c_min_stats_dict,
                ax=ax,
                y_axis=y_axis,
            )

    plt.legend(title='Optimization method', fontsize=6)
    fig.tight_layout()

    return fig, c_min_stats_dict


if __name__ == '__main__':

    plot_scenario = 'sfbo_vs_adaptive_table'

    experiment_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_v15/combined_experiment"
    sobol_path = "/home/leoguo/GitHub/MFB/studies/_datasets"

    doe_data = pd.read_csv(experiment_path + "/doe_data.csv",
                           header=[0, 1], index_col=0)

    doe_data = doe_data.drop(
        doe_data[doe_data.output.y_rec == 'ERROR'].index).dropna()

    ## CHECK UNIQUE COLUMN VALUES BEFORE SLICING ##
    unique_values = [pd.unique(doe_data.input[col]) for col in doe_data.input]
    column_names_of_interest = list(doe_data.input.columns[
        [len(column_unique_values) > 1 for column_unique_values in unique_values]
    ])
    print(column_names_of_interest)
    ##

    doe_data_input_unique = {}
    for column in doe_data.input.columns:
        doe_data_input_unique[column] = pd.unique(doe_data.input[column])

    fig_parameter_names = [
        "data_dimensionality",
        "data_fun_name",
        "data_aug_coeff",
        "data_initial_doe_size_hf",
        "data_initial_doe_size_lf",
        "regression_type",
        "optimization_lf_cost",
    ]

    curve_parameter_names = [
        "regression_covar_base_name",
        "regression_gp_initialization",
        "optimization_hyperparameter_selection",
        "optimization_acquisition_type",
        "optimization_input_distance_threshold",
        "optimization_input_distance_threshold_lf",
        "optimization_budget",
        "optimization_gpi_r2_threshold",
        "optimization_gpi_n_check_factor",
        "optimization_acq_fidelity_terms",
        "optimization_fidelity_selection_control",
        "optimization_fidelity_selection_adaptive",
        # "data_aug_coeff",
        # "data_initial_doe_size_hf",
        # "regression_type",
        # "optimization_lf_cost",
    ]

    if plot_scenario == 'sfbo_vs_mfbo':
        fig_parameter_names.remove("data_aug_coeff")
        fig_parameter_names.remove("data_initial_doe_size_hf")
        fig_parameter_names.remove("regression_type")
        fig_parameter_names.remove("optimization_lf_cost")

        curve_parameter_names.append("data_aug_coeff")
        curve_parameter_names.append("data_initial_doe_size_hf")
        curve_parameter_names.append("regression_type")
        curve_parameter_names.append("optimization_lf_cost")

    fig_parameter_lists = [doe_data_input_unique[name]
                           for name in fig_parameter_names]

    curve_parameter_lists = [doe_data_input_unique[name]
                             for name in curve_parameter_names]

    name = dict(
        random='rand.',
        multinomial='mult.',
        fixed='fix.',
        RBFKernel='RBF',
        MaternKernel='Mat.',
        RQKernel='RQ',
        ProbabilityOfImprovement='PI',
        ExpectedImprovement='EI',
        LogExpectedImprovement='LogEI',
        LogProbabilityOfImprovement='LogPI',
        UpperConfidenceBound='UCB',
        adaptive='Ada',
        MultitaskGPR='MT',
        Cokgj='Cokgj',
    )

    # fig, ax = plt.subplots(1, 1, figsize=(4, 4))

    index_tuples_list = []
    table_data_list = []

    with open('/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_v15/filter_dicts.yaml', 'r') as stream:
        filters = yaml.safe_load(stream)

    for fig_i, fig_parameter_config in enumerate(itertools.product(*fig_parameter_lists)):

        index_tuples_list_fig = []

        if plot_scenario == 'sfbo_vs_mfbo':
            (data_dimensionality,
             data_fun_name,
             data_initial_doe_size_lf,) = fig_parameter_config
        else:
            (data_dimensionality,
             data_fun_name,
             data_aug_coeff,
             data_initial_doe_size_hf,
             data_initial_doe_size_lf,
             regression_type,
             optimization_lf_cost,) = fig_parameter_config

        fig_parameter_dict = dict(
            zip(fig_parameter_names, fig_parameter_config))

        #############
        # Filtering #
        #############

        if not all(fig_parameter_dict[key] in val for key, val in filters[plot_scenario]['figure_parameters'].items()):
            continue

        if (data_fun_name, data_dimensionality) not in zip(['AlpineN2', 'AlpineN2', 'HappyCat', 'Schwefel', 'Sphere'], [3, 5, 5, 4, 6]):
            continue
        if plot_scenario != 'sfbo_vs_mfbo':
            if regression_type == 'Sogpr' and data_initial_doe_size_hf != 64:
                continue

        fun_class = [
            f for f in mfb.functions.FUNCTIONS if f.__name__ == data_fun_name
        ][0]

        fun = fun_class(
            dimensionality=data_dimensionality,
            scale_bounds=np.tile([0.0, 1.0], (data_dimensionality, 1)),
            offset=False,
        )
        fun_min = fun.get_global_minimum(
            d=data_dimensionality)[-1][0].flatten()

        doe_data_fig = doe_data[
            (doe_data.input.data_dimensionality == data_dimensionality) &
            (doe_data.input.data_fun_name == data_fun_name) &
            (doe_data.input.data_initial_doe_size_lf == data_initial_doe_size_lf)
        ]

        if plot_scenario != 'sfbo_vs_mfbo':
            doe_data_fig = doe_data_fig[
                (doe_data_fig.input.data_aug_coeff == data_aug_coeff) &
                (doe_data_fig.input.data_initial_doe_size_hf ==
                 data_initial_doe_size_hf) &
                (doe_data_fig.input.regression_type == regression_type) &
                (doe_data_fig.input.optimization_lf_cost == optimization_lf_cost)
            ]

        if len(doe_data_fig) != 0:

            print()
            print('------------------------------------------------------------------')
            print()
            print('Objective figure:')
            print()
            for key in fig_parameter_dict:
                print(key, ':', fig_parameter_dict[key])
            print()
            print('Curves:')

            fig_obj, c_min_stats_dict = build_history_figure(
                doe_data_fig=doe_data_fig,
                y_axis='objective',
                **fig_parameter_dict,
                random_search='sobol' in plot_scenario,
            )

            if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table']:

                BO_stats = [value for (key, value) in c_min_stats_dict.items(
                ) if 'BO(' in key]

                BO_adaptive_improvement_stats = {}
                BO_GPi_stats = []
                for (key, value) in c_min_stats_dict.items():
                    if 'BO(' not in key:
                        if 'GPi' in key and 'Ada' in key:
                            BO_stats_median = np.median(BO_stats, axis=0)
                        else:
                            for acq_name in ['LogEI', 'LogPI', 'UCB']:
                                if acq_name in key:
                                    BO_acq_stats = [value for (key, value) in c_min_stats_dict.items(
                                    ) if 'BO(' in key and acq_name in key]
                                    BO_stats_median = np.median(
                                        BO_acq_stats, axis=0)
                            for covar_name in ['RBF', 'Mat.', 'RQ']:
                                if covar_name in key:
                                    BO_covar_stats = [value for (key, value) in c_min_stats_dict.items(
                                    ) if 'BO(' in key and covar_name in key]
                                    BO_stats_median = np.median(
                                        BO_covar_stats, axis=0)

                        BO_adaptive_improvement_stats_value = np.median(
                            100 * (1 - np.array(value) / BO_stats_median), axis=-1)
                        BO_adaptive_improvement_stats[key] = BO_adaptive_improvement_stats_value

                if plot_scenario == 'mfbo_vs_adaptive_table':
                    sels = ['$\mathrm{Sel}_{\mathrm{Cat}}$', '']
                elif plot_scenario == 'sfbo_vs_adaptive_table':
                    sels = ['$\mathrm{Sel}_{\mathrm{Cat}}$',
                            '$\mathrm{Sel}_{U}$', '']

                for model_init in ['No GPi', 'GPi']:
                    for adaptivity in ['No Ada', 'Ada', 'iAda']:
                        for sel in sels:
                            if model_init == 'No GPi' and adaptivity == 'No Ada' and sel != '':
                                continue
                            if bool(adaptivity == 'No Ada') ^ bool(sel == ''):
                                continue

                            index_tuples_list_fig.append(
                                (
                                    '%s-%dD' % (data_fun_name,
                                                data_dimensionality),
                                    model_init,
                                    adaptivity,
                                    sel,
                                )
                            )

                BO_adaptive_category_improvement_stats = []
                for index_tuple in index_tuples_list_fig:
                    if 'GPi' in index_tuple and 'Ada' in index_tuple or 'iAda' in index_tuple:
                        if 'Ada' in index_tuple:
                            if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                                BO_GPi_Ada_Cat_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                                ) if 'BO-GPi-Ada(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                                BO_adaptive_category_improvement_stats.append(np.median(
                                    BO_GPi_Ada_Cat_stats, axis=0))
                            elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                                BO_GPi_Ada_U_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                                ) if 'BO-GPi-Ada(' in key and '$\\mathrm{Sel}_{U}$' in key]
                                BO_adaptive_category_improvement_stats.append(np.median(
                                    BO_GPi_Ada_U_stats, axis=0))
                        elif 'iAda' in index_tuple:
                            if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                                BO_GPi_iAda_Cat_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                                ) if 'BO-GPi-iAda(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                                BO_adaptive_category_improvement_stats.append(np.median(
                                    BO_GPi_iAda_Cat_stats, axis=0))
                            elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                                BO_GPi_iAda_U_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                                ) if 'BO-GPi-iAda(' in key and '$\\mathrm{Sel}_{U}$' in key]
                                BO_adaptive_category_improvement_stats.append(np.median(
                                    BO_GPi_iAda_U_stats, axis=0))
                    elif 'GPi' in index_tuple:
                        BO_GPi_stats = [value for (
                            key, value) in BO_adaptive_improvement_stats.items() if 'BO-GPi(' in key]
                        BO_adaptive_category_improvement_stats.append(np.median(
                            BO_GPi_stats, axis=0))
                    elif 'Ada' in index_tuple:
                        if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                            BO_Ada_Cat_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                            ) if 'BO-Ada(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                            BO_adaptive_category_improvement_stats.append(np.median(
                                BO_Ada_Cat_stats, axis=0))
                        elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                            BO_Ada_U_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                            ) if 'BO-Ada(' in key and '$\\mathrm{Sel}_{U}$' in key]
                            BO_adaptive_category_improvement_stats.append(np.median(
                                BO_Ada_U_stats, axis=0))
                    elif 'iAda' in index_tuple:
                        if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                            BO_iAda_Cat_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                            ) if 'BO-iAda(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                            BO_adaptive_category_improvement_stats.append(np.median(
                                BO_iAda_Cat_stats, axis=0))
                        elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                            BO_iAda_U_stats = [value for (key, value) in BO_adaptive_improvement_stats.items(
                            ) if 'BO-iAda(' in key and '$\\mathrm{Sel}_{U}$' in key]
                            BO_adaptive_category_improvement_stats.append(np.median(
                                BO_iAda_U_stats, axis=0))
                    else:
                        BO_adaptive_category_improvement_stats.append(
                            np.zeros(5))

                BO_adaptive_category_improvement_stats

                table_data_list.append(BO_adaptive_category_improvement_stats)
                index_tuples_list.append(index_tuples_list_fig)

            if plot_scenario == 'sfbo_vs_mfbo':
                BO_stats = [value for (key, value) in c_min_stats_dict.items(
                ) if not 'Cokgj' in key and not 'MTBO' in key]
                BO_stats_median = np.median(BO_stats, axis=0)

                CokgjBO_stats = [value for (key, value) in c_min_stats_dict.items()
                                 if 'Cokgj' in key]
                CokgjBO_stats_median = np.median(CokgjBO_stats, axis=0)
                CokgjBO_improvement_stats = np.median(
                    100 * (1 - np.array(CokgjBO_stats_median) / BO_stats_median), axis=1)
                index_tuples_list.append(
                    (
                        '%s-%dD' % (data_fun_name, data_dimensionality),
                        'CokgjBO',
                    )
                )
                table_data_list.append(CokgjBO_improvement_stats)

                MTBO_stats = [value for (key, value) in c_min_stats_dict.items()
                              if 'MTBO' in key]
                MTBO_stats_median = np.median(MTBO_stats, axis=0)
                MTBO_improvement_stats = np.median(
                    100 * (1 - np.array(MTBO_stats_median) / BO_stats_median), axis=1)
                index_tuples_list.append(
                    (
                        '%s-%dD' % (data_fun_name, data_dimensionality),
                        'MTBO',
                    )
                )
                table_data_list.append(MTBO_improvement_stats)


            fig_obj.savefig(
                "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_v15/img/obj_%s_%s.svg" % (plot_scenario, str(
                    fig_parameter_config))
            )
    if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table', 'sfbo_vs_mfbo']:
        # if plot_scenario in ['sfbo_vs_adaptive_table', 'sfbo_vs_mfbo']:
        if plot_scenario != 'sfbo_vs_mfbo':
            index_tuples_list = [a for b in index_tuples_list for a in b]
            table_data_list = [a for b in table_data_list for a in b]
            index_names = ('Objective', 'Model init.', 'Adaptivity',
                           'Sel',)

        if plot_scenario == 'sfbo_vs_mfbo':
            index_names = ('Objective', 'Multi-fidelity regression method')

        table_index = pd.MultiIndex.from_tuples(
            index_tuples_list, names=index_names)
        table_columns = pd.MultiIndex.from_product(
            [['Relative improvement per quartile (\%)'],
                ['$Q_0$', '$Q_1$', '$Q_2$', '$Q_3$', '$Q_4$']]
        )

        table_df = pd.DataFrame(
            data=table_data_list,
            index=table_index,
            columns=table_columns,
        )
        table_df[table_df < -50.] = -50.

        styler = table_df.style
        styler.background_gradient(cmap="RdYlGn", vmin=-100., vmax=100.)

        styler.format(precision=1).to_latex(
            buf="/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_v15/tables/table_%s.txt" % plot_scenario,
            convert_css=True,
            clines="all;data",
            hrules=True,
        )

    plt.show()
