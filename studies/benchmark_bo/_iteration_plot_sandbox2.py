import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import mfb
import itertools
import yaml
from itertools import cycle
import matplotlib.colors as mcolors


def build_history_curve(
    doe_data_curve,
    fig_parameter_dict,
    curve_parameter_dict,
    ax,
    c_min_stats_dict=None,
    y_axis='objective',
):

    optimization_history_input_values_list = []
    c_min_output_values_list = []
    acquisition_history_values_list = []
    r2_history_values_list = []

    if 'optimization_budget' in fig_parameter_dict.keys():
        cost_grid = np.linspace(
            0, fig_parameter_dict['optimization_budget'],
            fig_parameter_dict['optimization_budget'] + 1
        )
    else:
        ...

    opt_time_list = []
    for data_seed in doe_data_input_unique['data_seed']:

        doe_data_seed = doe_data_curve[
            (doe_data_curve.input.data_seed == data_seed)
        ].iloc[:1]

        if len(doe_data_seed) == 0:
            continue

        optimization_history = pd.read_csv(
            experiment_path +
            '/optimization_histories/optimization_history_%d.csv' % doe_data_seed.index[
                0], header=[0, 1], index_col=0,
        )
        opt_time_list.append(
            doe_data_seed.output.opt_time.astype(float).values
        )

        if set(
            ['data_fun_name', 'data_dimensionality', 'data_fun_seed']
        ) <= fig_parameter_dict.keys():
            fun_class = mfb.functions.find_function(
                query=fig_parameter_dict['data_fun_name'])
            fun = fun_class(
                dimensionality=fig_parameter_dict['data_dimensionality'],
                scale_bounds=np.tile(
                    [0.0, 1.0], (fig_parameter_dict['data_dimensionality'], 1)),
                offset=False,
                seed=0 if pd.isna(
                    fig_parameter_dict['data_fun_seed']
                ) else fig_parameter_dict['data_fun_seed'],
            )

            fun_min = fun.get_global_minimum(
                d=fig_parameter_dict['data_dimensionality'])[-1][0].flatten()
        else:
            fun_min = 0.

        c_min_output_values_list = compile_cmins(
            fun_min,
            fig_parameter_dict,
            curve_parameter_dict,
            optimization_history_input_values_list,
            c_min_output_values_list,
            cost_grid,
            optimization_history,
        )

        if y_axis == 'score':
            r2_history = pd.read_csv(
                experiment_path +
                '/r2_histories/r2_history_%d.csv' % doe_data_seed.index[0], index_col=0
            )
            if len(r2_history.r2) == fig_parameter_dict['optimization_budget']:
                r2_history_values_list.append(
                    np.hstack(([1 - r2_history.r2.values[0]],
                               1 - r2_history.r2.values))
                )
            else:
                print('INHOMOGENEOUS PART')

        if curve_parameter_dict['optimization_acquisition_type'] == 'adaptive':
            acquisition_history = pd.read_csv(
                experiment_path +
                '/acquisition_histories/acquisition_history_%d.csv' % doe_data_seed.index[
                    0], index_col=0
            )
            acquisition_history_values_list.append(
                acquisition_history.values
            )

    # print(np.median(opt_time_list) / 400)

    label = build_label(
        fig_parameter_dict,
        curve_parameter_dict,
    )

    if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table', 'ots_methods_figure']:
        if 'BO(' in label:
            color = 'k'
        else:
            color = None
    else:
        color = None

    plot_curve(
        ax,
        y_axis,
        c_min_output_values_list,
        r2_history_values_list,
        cost_grid,
        label,
        color,
        c_min_stats_dict,
    )

    return c_min_stats_dict


def plot_curve(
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

        p = ax.plot(cost_grid, c_min_median, label=label,
                    color=color,)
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
    fig_parameter_dict,
    curve_parameter_dict,
):

    if curve_parameter_dict['regression_covar_base_name'] == 'adaptive':
        if 'adaptive' in curve_parameter_dict['optimization_acquisition_type']:
            if pd.isna(curve_parameter_dict['optimization_input_distance_threshold_programming']):
                label = 'BO-GPi-Ada('
            else:
                label = 'BO-GPi-iAda('
        else:
            label = 'BO-GPi('
    else:
        if 'adaptive' in curve_parameter_dict['optimization_acquisition_type']:
            if pd.isna(curve_parameter_dict['optimization_input_distance_threshold_programming']):
                label = 'BO-Ada('
            else:
                label = 'BO-iAda('
        else:
            label = 'BO('

    if fig_parameter_dict['regression_type'] != 'Sogpr':
        label = name[fig_parameter_dict['regression_type']] + label

    if 'adaptive' not in curve_parameter_dict['optimization_acquisition_type']:
        label += '$\\alpha_{\\mathrm{%s}}$' % name[curve_parameter_dict['optimization_acquisition_type']]

    if 'multinomial' in curve_parameter_dict['optimization_acquisition_type']:
        label += '$\mathrm{Sel}_{\mathrm{Cat}}$'
    elif 'random' in curve_parameter_dict['optimization_acquisition_type']:
        label += '$\mathrm{Sel}_{U}$'

    if curve_parameter_dict['regression_covar_base_name'] != 'adaptive':
        label += ', $\kappa_{\\mathrm{%s}}$' % name[curve_parameter_dict['regression_covar_base_name']]

    label += ')'

    return label


def compile_cmins(
    fun_min,
    fig_parameter_dict,
    curve_parameter_dict,
    optimization_history_input_values_list,
    c_min_output_values_list,
    cost_grid,
    optimization_history,
):

    if fig_parameter_dict['regression_type'] == 'Sogpr':
        optimization_history_input_values_list.append(
            optimization_history.input.values
        )

        if fig_parameter_dict['data_sampling_type'] == 'Saltelli':
            data_initial_doe_size = fig_parameter_dict['data_initial_doe_size_hf'] - \
                fig_parameter_dict['data_initial_doe_size_hf'] % (
                    fig_parameter_dict['data_dimensionality'] + 2)

            if 'data_dimensionality_reduced' in fig_parameter_dict.keys():
                data_initial_doe_size = data_initial_doe_size - \
                    data_initial_doe_size % (
                        fig_parameter_dict['data_dimensionality'] - fig_parameter_dict['data_dimensionality_reduced'] + 2)
        else:
            data_initial_doe_size = fig_parameter_dict['data_initial_doe_size_hf']

        c_min_output_values = np.minimum.accumulate(
            optimization_history.output.values.flatten(
            )[data_initial_doe_size - 1:]
        )

        if len(c_min_output_values) == fig_parameter_dict['optimization_budget'] + 1:
            c_min_output_values_list.append(
                c_min_output_values - fun_min
            )

        else:
            print('INHOMOGENEOUS PART')

    else:
        optimization_history_input_values_list.append(
            optimization_history.input.values[:, 1:]
        )

        data_initial_doe_size = int(fig_parameter_dict['data_initial_doe_size_hf'] +
                                    fig_parameter_dict['data_initial_doe_size_lf'])

        optimization_history_progress = np.minimum.accumulate(
            optimization_history[data_initial_doe_size - 1:].loc[optimization_history.input.fidelity == 1.].output.values.flatten(
            )
        )

        optimization_cost_progress = np.cumsum(
            (1 - fig_parameter_dict['data_lf_cost']) *
            optimization_history.input.fidelity[data_initial_doe_size - 1:] +
            fig_parameter_dict['data_lf_cost']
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
    fig_parameter_dict,
    y_axis='objective',
):

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    ax.set_yscale('log')

    if pd.isna(fig_parameter_dict['data_initial_doe_size_lf']) or pd.isna(fig_parameter_dict['data_lf_cost']):
        ax.set_title(
            '$f$ = %s-%dD, $N$ = %d' %
            (
                fig_parameter_dict['data_fun_name'],
                fig_parameter_dict['data_dimensionality'],
                fig_parameter_dict['data_initial_doe_size_hf'],
            )
        )
        ax.set_xlabel('Iteration')
    else:
        ax.set_title(
            '$f$ = %s-%dD\n$\mathbf{N}$ = (%d, %d), c(1) = %.2f' %
            (
                fig_parameter_dict['data_fun_name'],
                fig_parameter_dict['data_dimensionality'],
                fig_parameter_dict['data_initial_doe_size_hf'],
                fig_parameter_dict['data_initial_doe_size_lf'],
                fig_parameter_dict['data_lf_cost'],
            ),
            fontsize=10
        )
        ax.set_xlabel('Expended budget')

    n_check_plotted = False
    c_min_stats_dict = {}
    n_curves = 0

    for _, curve_parameter_config in enumerate(itertools.product(*curve_parameter_lists)):

        curve_parameter_dict = dict(
            zip(curve_parameter_names, curve_parameter_config))

        curve_parameter_dict

        curve_bool = (
            (
                fig_parameter_dict['regression_type'] == 'Sogpr'
                and pd.isna(fig_parameter_dict['data_initial_doe_size_lf'])
                and pd.isna(fig_parameter_dict['data_target_corr'])
                and pd.isna(fig_parameter_dict['data_lf_cost'])
                and pd.isna(fig_parameter_dict['optimization_iterations'])
            )
            or (
                fig_parameter_dict['regression_type'] != 'Sogpr'
                and not pd.isna(fig_parameter_dict['data_initial_doe_size_lf'])
                and not pd.isna(fig_parameter_dict['data_target_corr'])
                and not pd.isna(fig_parameter_dict['data_lf_cost'])
                and not pd.isna(fig_parameter_dict['optimization_iterations'])
            )
        ) and not (
            'adaptive' not in curve_parameter_dict['optimization_acquisition_type']
            and not pd.isna(curve_parameter_dict['optimization_input_distance_threshold_programming'])
        )

        if not curve_bool:
            continue

        ##############################
        # Dictionary-based filtering #
        ##############################

        if not all(curve_parameter_dict[key] in val or None in val for key, val in filters[plot_scenario]['curve_parameters'].items()):
            continue

        if curve_parameter_dict['regression_covar_base_name'] == 'adaptive' and not n_check_plotted:
            n_check_plotted = True
            init_train_size = fig_parameter_dict['data_initial_doe_size_hf'] * 0.8
            x_gp_init = np.floor(
                init_train_size * 1.5 ** np.arange(6))
            x_gp_init = x_gp_init[x_gp_init <=
                                  fig_parameter_dict['optimization_budget']]
            for x in x_gp_init:
                ax.axvline(x=x, linestyle='--', color='k', alpha=.25)

        curve_index_filter_list = []
        for key, value in curve_parameter_dict.items():
            curve_index_filter_list.append(
                pd.isna(doe_data_fig.input[key]) +
                (doe_data_fig.input[key] == value)
            )
        curve_index_filter = np.prod(
            curve_index_filter_list, axis=0).astype(bool)

        doe_data_curve = doe_data_fig[curve_index_filter]

        if len(doe_data_curve) != 0:
            n_curves += 1

            print()
            for key in curve_parameter_dict:
                print(key, ':', curve_parameter_dict[key])

            c_min_stats_dict = build_history_curve(
                doe_data_curve=doe_data_curve,
                fig_parameter_dict=fig_parameter_dict,
                curve_parameter_dict=curve_parameter_dict,
                c_min_stats_dict=c_min_stats_dict,
                ax=ax,
                y_axis=y_axis,
            )

    plt.legend(
        title='Optimization method',
    )
    fig.tight_layout()

    return fig, c_min_stats_dict


if __name__ == '__main__':

    plot_scenario = 'v17_test'

    experiment_version = 'v17'
    total_parameter_version = 'v17'

    experiment_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/combined_experiment" % experiment_version
    sobol_path = "/home/leoguo/GitHub/MFB/studies/_datasets"
    ots_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/_ots_data"

    doe_data = pd.read_csv(experiment_path + "/doe_data.csv",
                           header=[0, 1], index_col=0)

    doe_data = doe_data.drop(
        doe_data[doe_data.output.y_rec == 'ERROR'].index)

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

    with open('/home/leoguo/GitHub/MFB/studies/benchmark_bo/total_parameter_names.yaml', 'r') as stream:
        parameter_names_lists = yaml.safe_load(stream)

    fig_parameter_names = parameter_names_lists[total_parameter_version]['fig_parameter_names']
    curve_parameter_names = parameter_names_lists[total_parameter_version]['curve_parameter_names']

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

    colorcycler = cycle(list(mcolors.CSS4_COLORS))

    index_tuples_list = []
    table_data_list = []

    with open('/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/filter_dicts.yaml' % experiment_version, 'r') as stream:
        filters = yaml.safe_load(stream)

    for fig_i, fig_parameter_config in enumerate(itertools.product(*fig_parameter_lists)):

        index_tuples_list_fig = []

        fig_parameter_dict = dict(
            zip(fig_parameter_names, fig_parameter_config))

        fig_bool = (
            (
                fig_parameter_dict['regression_type'] == 'Sogpr'
                and pd.isna(fig_parameter_dict['data_initial_doe_size_lf'])
                and pd.isna(fig_parameter_dict['data_target_corr'])
                and pd.isna(fig_parameter_dict['data_lf_cost'])
                and pd.isna(fig_parameter_dict['optimization_iterations'])
            )
            or (
                fig_parameter_dict['regression_type'] != 'Sogpr'
                and not pd.isna(fig_parameter_dict['data_initial_doe_size_lf'])
                and not pd.isna(fig_parameter_dict['data_target_corr'])
                and not pd.isna(fig_parameter_dict['data_lf_cost'])
                and not pd.isna(fig_parameter_dict['optimization_iterations'])
            )
        )

        if not fig_bool:
            continue

        #############
        # Filtering #
        #############

        if not all(fig_parameter_dict[key] in val or None in val for key, val in filters[plot_scenario]['figure_parameters'].items()):
            continue

        fig_index_filter_list = []
        for key, value in fig_parameter_dict.items():
            fig_index_filter_list.append(
                pd.isna(doe_data.input[key]) + (doe_data.input[key] == value)
            )
        fig_index_filter = np.prod(fig_index_filter_list, axis=0).astype(bool)

        doe_data_fig = doe_data[fig_index_filter]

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
                fig_parameter_dict=fig_parameter_dict,
                y_axis='objective',
            )

            # BO_stats = [value for (
            #     key, value) in c_min_stats_dict.items() if 'BO(' in key]

            # if plot_scenario == 'mfbo_vs_adaptive_table':
            #     sels = ['$\mathrm{Sel}_{\mathrm{Cat}}$', '']
            # elif plot_scenario == 'sfbo_vs_adaptive_table':
            #     sels = ['$\mathrm{Sel}_{\mathrm{Cat}}$',
            #             '$\mathrm{Sel}_{U}$', '']

            # sels = ['$\mathrm{Sel}_{\mathrm{Cat}}$', '']

            # for model_init in ['No GPi', 'GPi']:
            #     for adaptivity in ['No Ada', 'Ada', 'iAda']:
            #         for sel in sels:
            #             if model_init == 'No GPi' and adaptivity == 'No Ada' and sel != '':
            #                 continue
            #             if bool(adaptivity == 'No Ada') ^ bool(sel == ''):
            #                 continue

            #             index_tuples_list_fig.append(
            #                 (
            #                     '%s-%dD' % (fig_parameter_dict['data_fun_name'],
            #                                 fig_parameter_dict['data_dimensionality']),
            #                     model_init,
            #                     adaptivity,
            #                     sel,
            #                 )
            #             )
            # BO_adaptive_category_stats = {}
            # for index_tuple in index_tuples_list_fig:
            #     if 'GPi' in index_tuple and ('Ada' in index_tuple or 'iAda' in index_tuple):
            #         if 'Ada' in index_tuple:
            #             if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
            #                 BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #                 ) if 'BO-GPi-Ada(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
            #             elif '$\\mathrm{Sel}_{U}$' in index_tuple:
            #                 BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #                 ) if 'BO-GPi-Ada(' in key and '$\\mathrm{Sel}_{U}$' in key]
            #         elif 'iAda' in index_tuple:
            #             if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
            #                 BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #                 ) if 'BO-GPi-iAda(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
            #             elif '$\\mathrm{Sel}_{U}$' in index_tuple:
            #                 BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #                 ) if 'BO-GPi-iAda(' in key and '$\\mathrm{Sel}_{U}$' in key]
            #     elif 'GPi' in index_tuple:
            #         BO_adaptive_stats = [value for (
            #             key, value) in c_min_stats_dict.items() if 'BO-GPi(' in key]
            #     elif 'Ada' in index_tuple:
            #         if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
            #             BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #             ) if 'BO-Ada(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
            #         elif '$\\mathrm{Sel}_{U}$' in index_tuple:
            #             BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #             ) if 'BO-Ada(' in key and '$\\mathrm{Sel}_{U}$' in key]
            #     elif 'iAda' in index_tuple:
            #         if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
            #             BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #             ) if 'BO-iAda(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
            #         elif '$\\mathrm{Sel}_{U}$' in index_tuple:
            #             BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
            #             ) if 'BO-iAda(' in key and '$\\mathrm{Sel}_{U}$' in key]
            #     else:
            #         BO_adaptive_stats = [np.zeros((5, 401))]

            #     BO_adaptive_category_stats[index_tuple] = np.array(
            #         BO_adaptive_stats)

            # BO_stats_q = np.quantile(
            #     BO_stats, q=filters[plot_scenario]['q'], axis=0)

            # BO_adaptive_category_improvement_stats = []
            # for (index, opt_stat) in BO_adaptive_category_stats.items():
            #     if 'No GPi' in index and 'No Ada' in index:
            #         BO_adaptive_category_improvement_stats.append(
            #             np.zeros(5)
            #         )
            #     else:
            #         BO_adaptive_stats_q = np.quantile(
            #             opt_stat, q=filters[plot_scenario]['q'], axis=0)
            #         BO_adaptive_category_improvement_stats.append(
            #             np.median(
            #                 100 * (1 - BO_adaptive_stats_q / BO_stats_q), axis=-1)
            #         )

            # table_data_list.append(BO_adaptive_category_improvement_stats)
            # index_tuples_list.append(index_tuples_list_fig)

            # if plot_scenario == 'sfbo_vs_mfbo':
            #     BO_stats = [value for (key, value) in c_min_stats_dict.items(
            #     ) if not 'Cokgj' in key and not 'MTBO' in key]
            #     BO_stats_median = np.median(BO_stats, axis=0)

            #     CokgjBO_stats = [value for (key, value) in c_min_stats_dict.items()
            #                      if 'Cokgj' in key]
            #     CokgjBO_stats_median = np.median(CokgjBO_stats, axis=0)
            #     CokgjBO_improvement_stats = np.median(
            #         100 * (1 - np.array(CokgjBO_stats_median) / BO_stats_median), axis=1)
            #     index_tuples_list.append(
            #         (
            #             '%s-%dD' % (data_fun_name, data_dimensionality),
            #             'CokgjBO',
            #         )
            #     )
            #     table_data_list.append(CokgjBO_improvement_stats)

            #     MTBO_stats = [value for (key, value) in c_min_stats_dict.items()
            #                   if 'MTBO' in key]
            #     MTBO_stats_median = np.median(MTBO_stats, axis=0)
            #     MTBO_improvement_stats = np.median(
            #         100 * (1 - np.array(MTBO_stats_median) / BO_stats_median), axis=1)
            #     index_tuples_list.append(
            #         (
            #             '%s-%dD' % (data_fun_name, data_dimensionality),
            #             'MTBO',
            #         )
            #     )
            #     table_data_list.append(MTBO_improvement_stats)

            # index_tuples.append(index_tuple)

            # print()
            # print('------------------------------------------------------------------')
            # print()
            # print('Rel. MSE figure:')
            # print()
            # for key in fig_parameter_dict:
            #     print(key, ':', fig_parameter_dict[key])
            # print()
            # print('Curves:')

            # fig_score, _ = build_history_figure(
            #     doe_data_fig=doe_data_fig,
            #     y_axis='score',
            #     **fig_parameter_dict,
            # )

            # fig_obj.savefig(
            #     "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/img/obj_%s_%s.svg" % (experiment_version, plot_scenario, str(
            #         fig_parameter_config))
            # )

            # fig_score.savefig(
            #     "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/img/score_%s_%s.svg" % (experiment_version, plot_scenario, str(
            #         fig_parameter_config))
            # )

    # if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table', 'sfbo_vs_mfbo'] or 'dimred_assist_mult_dim' in plot_scenario:

    # if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table', 'sfbo_vs_mfbo']:
    #     # if plot_scenario in ['sfbo_vs_adaptive_table', 'sfbo_vs_mfbo']:
    #     if plot_scenario != 'sfbo_vs_mfbo':
    #         index_tuples_list = [a for b in index_tuples_list for a in b]
    #         table_data_list = [a for b in table_data_list for a in b]
    #         index_names = ('Objective', 'Model init.', 'Adaptivity',
    #                        'Sel',)

    #     if plot_scenario == 'sfbo_vs_mfbo':
    #         index_names = ('Objective', 'Multi-fidelity regression method')

    #     table_index = pd.MultiIndex.from_tuples(
    #         index_tuples_list, names=index_names)

    #     buf = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/tables/table_%s_q%s.txt" % (
    #         experiment_version,
    #         plot_scenario, str(
    #             filters[plot_scenario]['q'])
    #     )

    # elif 'dimred_assist_mult_dim' in plot_scenario:
    #     table_index = pd.Index(
    #         data=index_tuples_list,
    #         name='No. of fixed dimensions'
    #     )

    #     buf = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/tables/table_%s.txt" % (
    #         experiment_version,
    #         plot_scenario,
    #     )

    # index_names = ('Objective', 'Model init.', 'Adaptivity',
    #                'Sel',)

    # table_index = pd.MultiIndex.from_tuples(
    #     index_tuples_list, names=index_names)

    # table_columns = pd.MultiIndex.from_product(
    #     [['Relative improvement per quartile (\%)'],
    #         ['$Q_0$', '$Q_1$', '$Q_2$', '$Q_3$', '$Q_4$']]
    # )

    # table_df = pd.DataFrame(
    #     data=table_data_list,
    #     index=table_index,
    #     columns=table_columns,
    # )

    # if 'dimred_assist_mult_dim' in plot_scenario:
    #     table_df = table_df.sort_index()

    # table_df[table_df < -50.] = -50.

    # styler = table_df.style
    # styler.background_gradient(cmap="RdYlGn", vmin=-100., vmax=100.)

    # styler.format(precision=1).to_latex(
    #     buf=buf,
    #     convert_css=True,
    #     clines="all;data",
    #     hrules=True,
    # )

    plt.show()
