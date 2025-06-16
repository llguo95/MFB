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
    data_fun_name=None,
    # data_aug_coeff,
    data_fun_seed=None,
    data_reduction=None,
    data_dimensionality_reduced=None,
    data_initial_doe_size_hf=None,
    data_initial_doe_size_lf=None,
    data_sampling_type=None,
    regression_type=None,
    regression_covar_base_name=None,
    regression_gp_initialization=None,
    optimization_hyperparameter_selection=None,
    optimization_acquisition_type=None,
    optimization_input_distance_threshold=None,
    # optimization_input_distance_threshold_lf,
    optimization_budget=None,
    optimization_gpi_r2_threshold=None,
    optimization_gpi_n_check_factor=None,
    optimization_acq_fidelity_terms=None,
    optimization_fidelity_selection_control=None,
    optimization_fidelity_selection_adaptive=None,
    ax=None,
    optimization_lf_cost=None,
    random_search=False,
    ots=False,
    ots_method='basinhopping',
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

    opt_time_list = []
    for data_seed in doe_data_input_unique['data_seed']:

        doe_data_seed = doe_data_curve[
            (doe_data_curve.input.data_seed == data_seed)
        ].iloc[:1]

        if len(doe_data_seed) == 0 and not random_search:
            continue

        if random_search:
            optimization_history = pd.read_csv(
                sobol_path + '/%dD/%s_seed%d.csv' % (data_dimensionality, data_fun_name, data_seed), header=[0, 1], index_col=0,
            )
        elif ots:
            optimization_history = pd.read_csv(
                ots_path + '/%s_%dD/%s_seed%d.csv' % (data_fun_name, data_dimensionality, ots_method, data_seed), header=[0, 1], index_col=0,
            )
        else:
            optimization_history = pd.read_csv(
                experiment_path +
                '/optimization_histories/optimization_history_%d.csv' % doe_data_seed.index[
                    0], header=[0, 1], index_col=0,
            )
            opt_time_list.append(
                doe_data_seed.output.opt_time.astype(float).values
            )

        fun = fun_class(
            dimensionality=data_dimensionality,
            scale_bounds=np.tile([0.0, 1.0], (data_dimensionality, 1)),
            offset=False,
            seed=data_fun_seed,
        )

        if data_fun_name == 'SobolGstar':
            data_V_target = .05
            data_prescribed_sensitivity_target = float(
                doe_data_seed.input.data_prescribed_sensitivity_target.values)
            data_dimensionality_reduced = int(
                doe_data_seed.input.data_dimensionality_reduced.values)
            data_V_rest_target = ((1 + data_V_target) / (np.prod(1 + data_V_target * data_prescribed_sensitivity_target))
                                  ) ** (1 / (data_dimensionality - data_dimensionality_reduced)) - 1

            data_Vi_target = np.array(
                [data_V_target * data_prescribed_sensitivity_target] * data_dimensionality_reduced +
                [data_V_rest_target] *
                (data_dimensionality - data_dimensionality_reduced)
            )
            fun.set_Vi_target(data_Vi_target)

        if data_reduction == 'no_reduction' or data_reduction is None:
            data_dimensionality_reduced = None

        fun_min = fun.get_global_minimum(
            d=data_dimensionality)[-1][0].flatten()

        c_min_output_values_list = compile_cmins(
            fun_min,
            data_initial_doe_size_hf,
            data_initial_doe_size_lf,
            regression_type,
            optimization_budget,
            random_search,
            optimization_history_input_values_list,
            c_min_output_values_list,
            cost_grid,
            optimization_history,
            data_sampling_type=data_sampling_type,
            optimization_lf_cost=optimization_lf_cost,
            data_dimensionality_reduced=data_dimensionality_reduced,
        )

        if y_axis == 'score':
            r2_history = pd.read_csv(
                experiment_path +
                '/r2_histories/r2_history_%d.csv' % doe_data_seed.index[0], index_col=0
            )
            if len(r2_history.r2) == optimization_budget:
                r2_history_values_list.append(
                    np.hstack(([1 - r2_history.r2.values[0]],
                               1 - r2_history.r2.values))
                )
            else:
                print('INHOMOGENEOUS PART')

        if optimization_acquisition_type == 'adaptive':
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
        data_reduction,
        data_dimensionality_reduced,
        regression_type,
        regression_covar_base_name,
        regression_gp_initialization,
        optimization_hyperparameter_selection,
        optimization_acquisition_type,
        optimization_gpi_r2_threshold,
        optimization_gpi_n_check_factor,
        optimization_input_distance_threshold,
        optimization_acq_fidelity_terms,
        optimization_fidelity_selection_control,
        optimization_fidelity_selection_adaptive,
        random_search,
        ots,
        ots_method,
    )

    # if random_search:
    #     color = 'magenta'
    # # elif regression_type == 'Sogpr' or not regression_gp_initialization and not optimization_acquisition_type == 'adaptive':
    # if not regression_gp_initialization and not optimization_acquisition_type == 'adaptive':
    # if regression_type == 'Sogpr':
    if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table', 'ots_methods_figure']:
        if 'BO(' in label:
            color = 'k'
        else:
            color = None
    else:
        color = None

    # if regression_type != 'Sogpr':
    #     cost_grid += data_initial_doe_size_lf * optimization_lf_cost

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

        if plot_scenario == 'mfacq_fid_selection_comparison' and len(cost_grid) == 401:
            if data_fun_name == 'Sphere':
                return
            cost_grid = cost_grid[:201]
            c_min_median = c_min_median[:201]
            c_min_q0 = c_min_q0[:201]
            c_min_q1 = c_min_q1[:201]
            c_min_q3 = c_min_q3[:201]
            c_min_q4 = c_min_q4[:201]

        p = ax.plot(cost_grid, c_min_median, label=label,
                    color=color,)
        # color=next(colorcycler),)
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
    data_reduction,
    data_dimensionality_reduced,
    regression_type,
    regression_covar_base_name,
    regression_gp_initialization,
    optimization_hyperparameter_selection,
    optimization_acquisition_type,
    optimization_gpi_r2_threshold,
    optimization_gpi_n_check_factor,
    optimization_input_distance_threshold,
    optimization_acq_fidelity_terms,
    optimization_fidelity_selection_control,
    optimization_fidelity_selection_adaptive,
    random_search,
    ots,
    ots_method,
):

    label_inclusion_list = []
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
                           'sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_figure', 'mfbo_vs_adaptive_table',
                           'adaptive_sfbo_hyperparameters_R', 'adaptive_sfbo_hyperparameters_n',
                           'sfbo_vs_gpi_adaptive_figure', 'sfbo_vs_gpi_figure', 'dimred_assist_comparison', 'dimred_assist_mult_dim']:
        label_exclusion_list = [
            'optimization_acq_fidelity_terms',
            'optimization_fidelity_selection_control',
            'optimization_fidelity_selection_adaptive',
        ]

    if 'adaptive_sfbo_hyperparameters' in plot_scenario:
        label_exclusion_list += [
            'optimization_acquisition_type'
        ]

        label_inclusion_list = [
            'optimization_gpi_r2_threshold',
            'optimization_gpi_n_check_factor',
        ]

    if random_search:
        label = 'Sobol\' search'
    elif ots:
        label = ots_method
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

        if len(label_inclusion_list) > 0 and regression_gp_initialization:
            optimization_gpi_r2_threshold_label = optimization_gpi_r2_threshold if optimization_gpi_r2_threshold > -1 else -np.inf

            if plot_scenario == 'adaptive_sfbo_hyperparameters_R':
                label += '$R$ = %.2f' % optimization_gpi_r2_threshold_label
            if plot_scenario == 'adaptive_sfbo_hyperparameters_n':
                label += '$G$ = %.2f' % optimization_gpi_n_check_factor

        if 'optimization_acq_fidelity_terms' not in label_exclusion_list:
            label += ', %s' % optimization_acq_fidelity_terms

        if 'optimization_fidelity_selection_control' not in label_exclusion_list and optimization_fidelity_selection_control:
            if 'optimization_fidelity_selection_adaptive' not in label_exclusion_list and optimization_fidelity_selection_adaptive:
                label += ', fid-$\mathrm{Sel}_{\mathrm{Cat}}$'
            else:
                label += ', fid-$\mathrm{Sel}_{U}$'

        if 'dimred' in plot_scenario:
            if data_dimensionality_reduced is None:
                label += ', %s' % (data_reduction)
            else:
                label += ', %s, d = %d' % (data_reduction,
                                           data_dimensionality_reduced)

        label += ')'

    return label


def compile_cmins(
    fun_min,
    data_initial_doe_size_hf,
    data_initial_doe_size_lf,
    regression_type,
    optimization_budget,
    random_search,
    optimization_history_input_values_list,
    c_min_output_values_list,
    cost_grid,
    optimization_history,
    data_sampling_type=None,
    optimization_lf_cost=None,
    data_dimensionality_reduced=None,
):

    if regression_type == 'Sogpr' or random_search:
        optimization_history_input_values_list.append(
            optimization_history.input.values
        )

        if data_sampling_type is not None:
            data_initial_doe_size = data_initial_doe_size_hf - \
                data_initial_doe_size_hf % (data_dimensionality + 2)

            if data_dimensionality_reduced is not None:
                data_initial_doe_size = data_initial_doe_size - \
                    data_initial_doe_size % (
                        data_dimensionality - data_dimensionality_reduced + 2)
        else:
            data_initial_doe_size = data_initial_doe_size_hf

        if 'Borehole' not in data_fun_name:
            c_min_output_values = np.minimum.accumulate(
                optimization_history.output.values.flatten(
                )[data_initial_doe_size - 1:]
            )
        else:
            c_min_output_values = np.maximum.accumulate(
                optimization_history.output.values.flatten(
                )[data_initial_doe_size - 1:]
            )

        # if regression_type != 'Sogpr':
        if random_search:
            c_min_output_values = c_min_output_values[:optimization_budget + 1]

        if len(c_min_output_values) == optimization_budget + 1:
            if 'Borehole' not in data_fun_name:
                c_min_output_values_list.append(
                    c_min_output_values - fun_min
                )
            else:
                c_min_output_values_list.append(
                    fun_min - c_min_output_values
                )

        else:
            print('INHOMOGENEOUS PART')

    else:
        optimization_history_input_values_list.append(
            optimization_history.input.values[:, 1:]
        )

        data_initial_doe_size = data_initial_doe_size_hf + data_initial_doe_size_lf

        optimization_history_progress = np.minimum.accumulate(
            # optimization_history_progress = np.maximum.accumulate(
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
            # fun_min - optimization_history_output_grid
        )

    return c_min_output_values_list


def build_history_figure(
    doe_data_fig,
    data_initial_doe_size_hf=32,
    data_initial_doe_size_lf=32,
    optimization_lf_cost=0.25,
    y_axis='objective',
    random_search=False,
    ots=False,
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
    ots_plotted = False
    c_min_stats_dict = {}
    n_curves = 0

    for curve_i, curve_parameter_config in enumerate(itertools.product(*curve_parameter_lists)):

        curve_parameter_dict = dict(
            zip(curve_parameter_names, curve_parameter_config))

        ##############################
        # Dictionary-based filtering #
        ##############################

        if not all(curve_parameter_dict[key] in val for key, val in filters[plot_scenario]['curve_parameters'].items()):
            continue

        ########################
        # Cross-term filtering #
        ########################

        if 'regression_gp_initialization' in curve_parameter_names:
            regression_gp_initialization = curve_parameter_dict['regression_gp_initialization']
        if 'regression_covar_base_name' in curve_parameter_names:
            regression_covar_base_name = curve_parameter_dict['regression_covar_base_name']
        if 'optimization_acquisition_type' in curve_parameter_names:
            optimization_acquisition_type = curve_parameter_dict['optimization_acquisition_type']
        if 'optimization_input_distance_threshold' in curve_parameter_names:
            optimization_input_distance_threshold = curve_parameter_dict[
                'optimization_input_distance_threshold']
        if 'data_dimensionality_reduced' in curve_parameter_names:
            data_dimensionality_reduced = curve_parameter_dict[
                'data_dimensionality_reduced']
        if 'data_reduction' in curve_parameter_names:
            data_reduction = curve_parameter_dict[
                'data_reduction']
        if 'optimization_budget' in curve_parameter_names:
            optimization_budget = curve_parameter_dict[
                'optimization_budget']
        if 'optimization_gpi_n_check_factor' in curve_parameter_names:
            optimization_gpi_n_check_factor = curve_parameter_dict[
                'optimization_gpi_n_check_factor']

        # if curve_parameter_dict['data_fun_seed'] != 2:
        #     continue

        if 'adaptive_sfbo_hyperparameters' in plot_scenario:
            if regression_gp_initialization and regression_covar_base_name != 'MaternKernel':
                continue
            if not regression_gp_initialization:
                # optimization_gpi_r2_threshold = 0.7
                optimization_gpi_n_check_factor = 1.5
                # pass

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

        # if plot_scenario in ['sfbo_vs_adaptive_figure', 'sfbo_vs_gpi_adaptive_figure' 'mfbo_vs_adaptive_figure']:
        if plot_scenario in ['sfbo_vs_adaptive_figure'] and regression_gp_initialization:
            continue

        # if plot_scenario in ['sfbo_vs_gpi_adaptive_figure'] and not regression_gp_initialization and optimization_acquisition_type == 'adaptive' and optimization_input_distance_threshold == 'no_threshold':
        if plot_scenario in ['sfbo_vs_gpi_adaptive_figure']:
            if regression_gp_initialization and optimization_acquisition_type != 'adaptive':
                continue
            elif not regression_gp_initialization and optimization_acquisition_type == 'adaptive':
                continue
            elif not regression_gp_initialization and regression_covar_base_name == 'RBFKernel':
                continue
            elif regression_gp_initialization and optimization_input_distance_threshold == 'no_threshold':
                continue
            # if not regression_gp_initialization and optimization_acquisition_type != 'adaptive':
            #     continue
            # if plot_scenario in ['sfbo_vs_adaptive_figure', 'sfbo_vs_gpi_adaptive_figure']:
            #     regression_covar_base_name = 'RBFKernel'
            # else:
            #     regression_covar_base_name = 'MaternKernel'
        # elif not (optimization_acquisition_type == 'LogExpectedImprovement' and regression_covar_base_name == 'MaternKernel'):
        #     continue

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

        if plot_scenario == 'dimred_assist_comparison':
            if data_dimensionality_reduced == 1:
                continue
            if data_initial_doe_size_hf == 128 and data_reduction == 'STmin':
                continue
            if data_initial_doe_size_hf == 64 and data_reduction == 'no_reduction':
                continue

        if regression_gp_initialization and not n_check_plotted and 'mf' not in plot_scenario and 'adaptive_sfbo_hyperparameters' not in plot_scenario:
            n_check_plotted = True
            init_train_size = data_initial_doe_size_hf * 0.8
            x_gp_init = np.floor(
                init_train_size * (optimization_gpi_n_check_factor ** np.arange(6) - 1))
            x_gp_init = x_gp_init[x_gp_init <= optimization_budget]
            for x in x_gp_init:
                ax.axvline(x=x, linestyle='--', color='k', alpha=.25)

        curve_index_filter_list = []
        for key, value in curve_parameter_dict.items():
            curve_index_filter_list.append(
                doe_data_fig.input[key] == value
            )
        curve_index_filter = np.prod(
            curve_index_filter_list, axis=0).astype(bool)

        doe_data_curve = doe_data_fig[curve_index_filter]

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

            if ots and y_axis == 'objective' and not ots_plotted:
                print()
                print('OTS')
                ots_plotted = True

                ots_method_list = ['nelder-mead', 'powell', 'cg', 'bfgs', 'newton-cg', 'l-bfgs-b', 'tnc',
                                   'cobyla', 'slsqp', 'basinhopping', 'differential_evolution', 'dual_annealing']

                for ots_method in ots_method_list:
                    c_min_stats_dict = build_history_curve(
                        doe_data_curve=doe_data_curve,
                        **fig_parameter_dict,
                        **curve_parameter_dict,
                        c_min_stats_dict={},
                        ax=ax,
                        y_axis=y_axis,
                        ots=ots,
                        ots_method=ots_method,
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

    plt.legend(
        title='Optimization method',
        # fontsize=6,
        # loc='lower left',
        # ncols=2,
    )
    fig.tight_layout()

    return fig, c_min_stats_dict


if __name__ == '__main__':

    plot_scenario = 'sfbo_vs_gpi_adaptive_figure'

    experiment_version = 'v15'
    total_parameter_version = 'v15'

    experiment_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/combined_experiment" % experiment_version
    sobol_path = "/home/leoguo/GitHub/MFB/studies/_datasets"
    ots_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/_ots_data"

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

    fun_name_dimensionality_tuple_list = [
        ('AlpineN2', 3),
        ('AlpineN2', 5),
        ('Borehole', 8),
        ('Borehole_extended', 8),
        ('DixonPrice', 4),
        ('DixonPrice', 6),
        ('DixonPrice', 8),
        ('HappyCat', 4),
        ('HappyCat', 5),
        ('HappyCat', 6),
        ('HappyCat', 8),
        ('Rosenbrock', 4),
        ('Rosenbrock', 6),
        ('Rosenbrock', 8),
        ('Schwefel', 4),
        ('SobolGstar', 2),
        ('SobolGstar', 4),
        ('SobolGstar', 5),
        ('SobolGstar', 8),
        ('SobolGstar', 11),
        ('Sphere', 6),
    ]

    # fig, ax = plt.subplots(1, 1, figsize=(4, 4))

    index_tuples_list = []
    table_data_list = []

    with open('/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/filter_dicts.yaml' % experiment_version, 'r') as stream:
        filters = yaml.safe_load(stream)

    for fig_i, fig_parameter_config in enumerate(itertools.product(*fig_parameter_lists)):

        index_tuples_list_fig = []

        fig_parameter_dict = dict(
            zip(fig_parameter_names, fig_parameter_config))

        #############
        # Filtering #
        #############

        if not all(fig_parameter_dict[key] in val for key, val in filters[plot_scenario]['figure_parameters'].items()):
            continue

        if 'data_fun_name' in fig_parameter_names and 'data_dimensionality' in fig_parameter_names:

            data_fun_name = fig_parameter_dict['data_fun_name']
            data_dimensionality = fig_parameter_dict['data_dimensionality']

            if (data_fun_name, data_dimensionality) not in fun_name_dimensionality_tuple_list:
                continue

        if 'regression_type' in fig_parameter_names and 'data_initial_doe_size_hf' in fig_parameter_names:

            regression_type = fig_parameter_dict['data_fun_name']
            data_initial_doe_size_hf = fig_parameter_dict['data_initial_doe_size_hf']

            if plot_scenario not in ['sfbo_vs_adaptive_table', 'dimred_assist_comparison']:
                if regression_type == 'Sogpr' and data_initial_doe_size_hf != 64:
                    continue

        fun_class = [
            f for f in mfb.functions.FUNCTIONS if f.__name__ == data_fun_name
        ][0]

        fig_index_filter_list = []
        for key, value in fig_parameter_dict.items():
            fig_index_filter_list.append(
                doe_data.input[key] == value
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
                y_axis='objective',
                **fig_parameter_dict,
                random_search='sobol' in plot_scenario,
                ots='ots' in plot_scenario,
            )

            if 'dimred_assist_mult_dim' in plot_scenario:

                dimred_worstcase = np.array(
                    list(c_min_stats_dict.values())[0]
                )

                vanilla_worstcase = np.array(
                    list(c_min_stats_dict.values())[1]
                )

                improvement = np.median(100 * (1 - dimred_worstcase /
                                               vanilla_worstcase), axis=-1)

                table_data_list.append(improvement)
                index_tuples_list.append(
                    fig_parameter_dict['data_dimensionality_reduced'])

            if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table']:

                BO_stats = [value for (
                    key, value) in c_min_stats_dict.items() if 'BO(' in key]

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
                BO_adaptive_category_stats = {}
                for index_tuple in index_tuples_list_fig:
                    if 'GPi' in index_tuple and ('Ada' in index_tuple or 'iAda' in index_tuple):
                        if 'Ada' in index_tuple:
                            if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                                BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                                ) if 'BO-GPi-Ada(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                            elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                                BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                                ) if 'BO-GPi-Ada(' in key and '$\\mathrm{Sel}_{U}$' in key]
                        elif 'iAda' in index_tuple:
                            if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                                BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                                ) if 'BO-GPi-iAda(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                            elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                                BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                                ) if 'BO-GPi-iAda(' in key and '$\\mathrm{Sel}_{U}$' in key]
                    elif 'GPi' in index_tuple:
                        BO_adaptive_stats = [value for (
                            key, value) in c_min_stats_dict.items() if 'BO-GPi(' in key]
                    elif 'Ada' in index_tuple:
                        if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                            BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                            ) if 'BO-Ada(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                        elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                            BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                            ) if 'BO-Ada(' in key and '$\\mathrm{Sel}_{U}$' in key]
                    elif 'iAda' in index_tuple:
                        if '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in index_tuple:
                            BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                            ) if 'BO-iAda(' in key and '$\\mathrm{Sel}_{\\mathrm{Cat}}$' in key]
                        elif '$\\mathrm{Sel}_{U}$' in index_tuple:
                            BO_adaptive_stats = [value for (key, value) in c_min_stats_dict.items(
                            ) if 'BO-iAda(' in key and '$\\mathrm{Sel}_{U}$' in key]
                    else:
                        BO_adaptive_stats = [np.zeros((5, 401))]

                    BO_adaptive_category_stats[index_tuple] = np.array(
                        BO_adaptive_stats)

                BO_stats_q = np.quantile(
                    BO_stats, q=filters[plot_scenario]['q'], axis=0)

                BO_adaptive_category_improvement_stats = []
                for (index, opt_stat) in BO_adaptive_category_stats.items():
                    if 'No GPi' in index and 'No Ada' in index:
                        BO_adaptive_category_improvement_stats.append(
                            np.zeros(5)
                        )
                    else:
                        BO_adaptive_stats_q = np.quantile(
                            opt_stat, q=filters[plot_scenario]['q'], axis=0)
                        BO_adaptive_category_improvement_stats.append(
                            np.median(
                                100 * (1 - BO_adaptive_stats_q / BO_stats_q), axis=-1)
                        )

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

    if plot_scenario in ['sfbo_vs_adaptive_table', 'mfbo_vs_adaptive_table', 'sfbo_vs_mfbo'] or 'dimred_assist_mult_dim' in plot_scenario:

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

            buf = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/tables/table_%s_q%s.txt" % (
                experiment_version,
                plot_scenario, str(
                    filters[plot_scenario]['q'])
            )

        elif 'dimred_assist_mult_dim' in plot_scenario:
            table_index = pd.Index(
                data=index_tuples_list,
                name='No. of fixed dimensions'
            )

            buf = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_%s/tables/table_%s.txt" % (
                experiment_version,
                plot_scenario,
            )

        table_columns = pd.MultiIndex.from_product(
            [['Relative improvement per quartile (\%)'],
                ['$Q_0$', '$Q_1$', '$Q_2$', '$Q_3$', '$Q_4$']]
        )

        table_df = pd.DataFrame(
            data=table_data_list,
            index=table_index,
            columns=table_columns,
        )

        if 'dimred_assist_mult_dim' in plot_scenario:
            table_df = table_df.sort_index()

        table_df[table_df < -50.] = -50.

        styler = table_df.style
        styler.background_gradient(cmap="RdYlGn", vmin=-100., vmax=100.)

        # styler.format(precision=1).to_latex(
        #     buf=buf,
        #     convert_css=True,
        #     clines="all;data",
        #     hrules=True,
        # )

    plt.show()
