#                                                                       Modules
# =============================================================================

# Standard
import itertools
import os
from typing import OrderedDict

# Local
from mfb.machinelearning import gpr
from mfb.utils import gp_metrics

# Third-party
import f3dasm
import pandas as pd
import gpytorch
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


def dataset_to_informed_surrogate(
        regression_type,
        regression_input_data=None,
        regression_output_data=None,
        path: str = None,
        data_bounds: np.array = None,
        n_h: int = 32,
        n_l: int = 128,
        n_splits: int = 5,
        state_dict_path: OrderedDict = None,
        n_regression_seeds: int = 5,
):
    r"""A heuristic pipeline to build an informed surrogate Gaussian process model with given data.
    Args:
        regression_type: name of the employed regression type.
        regression_input_data: (optional) *normalized* and correctly formatted training input data for regressor training purposes.
        regression_output_data: (optional) *standardized* and correctly formatted training input data for regressor training purposes.
        path: object path or list of of object paths where the data is located. 
            This will be the standard path at which the PyTorch GP state dictionary (.pth) is stored.
        data_bounds: 2D array of numbers indicating the lower and upper bounds of each design parameter.
        n_h: (optional) restricted number of high-fidelity data points.
        n_l: (optional) restricted number of low-fidelity data points.
        n_splits: (optional) value for k in k-fold R^2 cross validation.
        state_dict_path: (optional) .pth path at which the state dictionary is to be saved.
    Returns:
        [Saves state_dict or state_dict_best_case.]
        regression_covar_base_name: name of the suggested regression base covariance kernel function.
        fix_name_value_list: informed list of tuples, each containing the name resp. value of the fixed parameter.
        r2_median: median R^2 score of the informed surrogate model across all validation folds and model parameter initializations.
        state_dict: the state dictionary of the informed GP model.
    """

    # if state_dict_path is None and path is None:
    #     raise Exception(
    #         "Please supply (desired) path to state dictionary or path to data."
    #     )

    # Get training data properties
    if regression_input_data is None or regression_output_data is None:
        state_dict_path, regression_input_data, regression_output_data = path_to_train_data(
            regression_type=regression_type,
            path=path,
            data_bounds=data_bounds,
            n_h=n_h,
            n_l=n_l,
            state_dict_path=state_dict_path,
        )

    # Initialize k-fold cross-validation splitter
    if type(n_splits) == list:
        kf = [
            KFold(n_splits=fidelity_n_splits) for fidelity_n_splits in n_splits
        ]
    else:
        kf = KFold(n_splits=n_splits)

    # Specify the list of all individual model parameter assumptions to be made
    if regression_type == 'Sogpr':
        fix_name_value_list_full = [
            ('noise', 1e-6),
            ('lengthscale_hf', .2),
            ('outputscale_hf', 1.),
        ]
    elif regression_type == 'Cokgj':
        fix_name_value_list_full = [
            ('noise', 1e-6),
            ('noise_hf', 1e-6),
            ('noise_lf', 1e-6),
            ('rho', 1.),
            ('lengthscale_hf', .2),
            ('lengthscale_lf', .2),
            ('outputscale_hf', 1.),
            ('outputscale_lf', 1.),
        ]
    elif regression_type == 'MultitaskGPR':
        fix_name_value_list_full = [
            ('noise', 1e-6),
            ('noise_hf', 1e-6),
            ('noise_lf', 1e-6),
            ('covar_factor', 1.),
            ('lengthscale_hf', .2),
            ('lengthscale_lf', .2),
            ('outputscale_hf', 1.),
            ('outputscale_lf', 1.),
        ]

    # Initialize best case scenarios
    r2_best_case = -np.inf
    state_dict_best_case = None
    regression_covar_base_name_best_case = None
    fix_name_value_list_best_case = None

    # Prioritize refining an existing initialized surrogate model parameter set
    if os.path.exists(state_dict_path):
        print()
        print('Prior surrogate model initialization found.')
        state_dict = torch.load(
            state_dict_path
        )
        regression_covar_base_name_init = state_dict.pop(
            'regression_covar_base_name'
        )
        fix_name_value_list_init = state_dict.pop(
            'fix_name_value_list'
        )

        state_dict_trial = state_dict
        regression_covar_base_name = regression_covar_base_name_init
        fix_name_value_list = fix_name_value_list_init

        r2_best_case, state_dict_best_case, regression_covar_base_name_best_case, fix_name_value_list_best_case, r2_list, state_dict_list = obtain_surrogate_statistics(
            regression_type=regression_type,
            data_bounds=data_bounds,
            regression_input_data=regression_input_data,
            regression_output_data=regression_output_data,
            kf=kf,
            fix_name_value_list=fix_name_value_list,
            regression_covar_base_name=regression_covar_base_name,
            r2_best_case=r2_best_case,
            state_dict_best_case=state_dict_best_case,
            regression_covar_base_name_best_case=regression_covar_base_name_best_case,
            fix_name_value_list_best_case=fix_name_value_list_best_case,
            state_dict_trial=state_dict_trial,
            n_regression_seeds=1,
        )

        # Calculate R^2 median statistic and make decision based on this value
        # Continue with general model parameter assumptions if R^2 statistic is insufficient
        r2_median = np.median(r2_list)
        print('median r2 score = %f' % r2_median)

        if r2_median > 0.95:
            state_dict = np.random.choice(
                np.array(state_dict_list)[
                    r2_list == np.amax(r2_list)
                ]
            )
            state_dict['regression_covar_base_name'] = regression_covar_base_name
            state_dict['fix_name_value_list'] = fix_name_value_list

            torch.save(
                state_dict, state_dict_path
            )
            return state_dict_path, state_dict
            # return regression_covar_base_name, fix_name_value_list, r2_median, state_dict
        else:
            print(
                'Prior surrogate model initialization is ill-informed. Proceeding with general assumptions.'
            )

    # Loop over all possible model parameter fixture assumption combinations to obtain surrogate statistics
    iterable = range(len(fix_name_value_list_full))
    r_r2_best_median = -np.inf
    for r in iterable:
        r_r2_stats = []
        if r > 2:
            # Break off the search in case more than 2 assumptions need to be made
            break
        for fix_name_value_indices in itertools.combinations(iterable=iterable, r=r):

            # Select the model parameters to be fixed
            fix_name_value_list = [
                fix_name_value_list_full[index] for index in fix_name_value_indices
            ]

            # for regression_covar_base_name in ['MaternKernel', 'RBFKernel', 'RQKernel']:
            for regression_covar_base_name in ['MaternKernel']:
                # for regression_covar_base_name in ['MaternKernel']:

                # print()
                print('kernel = %s, fixed parameters = %s' %
                      (regression_covar_base_name, fix_name_value_list)
                      )

                r2_best_case, state_dict_best_case, regression_covar_base_name_best_case, fix_name_value_list_best_case, r2_list, state_dict_list = obtain_surrogate_statistics(
                    regression_type=regression_type,
                    data_bounds=data_bounds,
                    regression_input_data=regression_input_data,
                    regression_output_data=regression_output_data,
                    kf=kf,
                    fix_name_value_list=fix_name_value_list,
                    regression_covar_base_name=regression_covar_base_name,
                    r2_best_case=r2_best_case,
                    state_dict_best_case=state_dict_best_case,
                    regression_covar_base_name_best_case=regression_covar_base_name_best_case,
                    fix_name_value_list_best_case=fix_name_value_list_best_case,
                    n_regression_seeds=n_regression_seeds,
                )

                # Calculate R^2 median statistic and make decision based on this value
                r2_median = np.median(r2_list)
                r_r2_stats.append(r2_median)
                # print('median r2 score = %f' % r2_median)

                if r2_median > 0.95:
                    print(
                        'Identified a set of assumptions that yield a statistically good GP surrogate.'
                    )
                    state_dict = np.random.choice(
                        np.array(state_dict_list)[
                            r2_list == np.amax(r2_list)
                        ]
                    )
                    state_dict['regression_covar_base_name'] = regression_covar_base_name
                    state_dict['fix_name_value_list'] = fix_name_value_list

                    torch.save(
                        state_dict, state_dict_path
                    )
                    return state_dict_path, state_dict
                    # return regression_covar_base_name, fix_name_value_list, r2_median, state_dict

        if np.median(r_r2_stats) > r_r2_best_median:
            r_r2_best_median = np.median(r_r2_stats)
        else:
            print("Terminating parameter model assumptions.")
            break

    # Return best (individual) case found so far
    print('No (reasonable) assumptions yield a statistically good GP surrogate. Consider using more training data.')
    print('Selecting best initialization found (r2 score = %f).' % r2_best_case)
    state_dict_best_case['regression_covar_base_name'] = regression_covar_base_name_best_case
    state_dict_best_case['fix_name_value_list'] = fix_name_value_list_best_case

    torch.save(
        state_dict_best_case, state_dict_path
    )
    return state_dict_path, state_dict_best_case
    # return regression_covar_base_name_best_case, fix_name_value_list_best_case, r2_best_case, state_dict_best_case


def path_to_train_data(
    regression_type,
    path,
    data_bounds,
    n_h,
    n_l,
    state_dict_path,
):
    r"""
    Args:
        regression_type: name of the employed regression type.
        path: object path or list of of object paths where the data is located. 
            This will be the standard path at which the PyTorch GP state dictionary (.pth) is stored.
        data_bounds: 2D array of numbers indicating the lower and upper bounds of each design parameter.
        n_h: (optional) restricted number of high-fidelity data points.
        n_l: (optional) restricted number of low-fidelity data points.
        state_dict_path: (optional) .pth path at which the state dictionary is to be saved.
    Returns:
        state_dict_path: (updated) .pth path at which the state dictionary is to be saved.
        data_parameter_domain: f3dasm.Domain object indicating the domain of the design parameters.
        regression_input_data: *normalized* and correctly formatted training input data for regressor training purposes.
        regression_output_data: *standardized* and correctly formatted training input data for regressor training purposes.
    """

    if type(path) == list:
        datasets = []
        for fidelity_path in path:
            data_path = fidelity_path + '.csv'
            df = pd.read_csv(
                data_path,
                header=[0, 1], index_col=0
            )
            datasets.append(df)

        if n_l is None:
            n_l = len(datasets[0])
        if n_h is None:
            n_h = len(datasets[1])

        if state_dict_path is None:
            state_dict_path = path[1] + \
                '_%s_nh%d_nl%d.pth' % (regression_type, n_h, n_l)

        regression_input_data = []
        regression_output_data = []
        for n_data, dataset in zip([n_l, n_h], datasets):
            regression_input_data_fidelity = (
                dataset[:n_data].input.values - data_bounds[:, 0]) / (data_bounds[:, 1] - data_bounds[:, 0])
            regression_input_data.append(regression_input_data_fidelity)

            scaler = StandardScaler()
            regression_output_data_fidelity = scaler.fit_transform(
                dataset[:n_data].output.values)
            regression_output_data.append(regression_output_data_fidelity)

    else:
        data_path = path + '.csv'
        df = pd.read_csv(
            data_path,
            header=[0, 1], index_col=0
        )

        if hasattr(df.input, 'fidelity'):
            datasets = []
            for fidelity in [0, 1]:
                datasets.append(
                    df[df.input.fidelity == fidelity].drop(
                        columns=[('input', 'fidelity')])
                )

            if n_l is None:
                n_l = len(datasets[0])
            if n_h is None:
                n_h = len(datasets[1])

            if state_dict_path is None:
                state_dict_path = path + \
                    '_%s_nh%d_nl%d.pth' % (regression_type, n_h, n_l)

            regression_input_data = []
            regression_output_data = []
            for n_data, dataset in zip([n_l, n_h], datasets):
                regression_input_data_fidelity = (
                    dataset[:n_data].input.values - data_bounds[:, 0]) / (data_bounds[:, 1] - data_bounds[:, 0])
                regression_input_data.append(regression_input_data_fidelity)

                scaler = StandardScaler()
                regression_output_data_fidelity = scaler.fit_transform(
                    dataset[:n_data].output.values)
                regression_output_data.append(regression_output_data_fidelity)

            return state_dict_path, regression_input_data, regression_output_data

        if n_h == None:
            n_h = len(df)

        if state_dict_path is None:
            state_dict_path = path + \
                '_%s_n%d.pth' % (regression_type, n_h)

        regression_input_data = (
            df[:n_h].input.values - data_bounds[:, 0]) / (data_bounds[:, 1] - data_bounds[:, 0])

        scaler = StandardScaler()
        regression_output_data = scaler.fit_transform(
            df[:n_h].output.values)

    return state_dict_path, regression_input_data, regression_output_data


def obtain_surrogate_statistics(
    regression_type: str,
    data_bounds,
    regression_input_data,
    regression_output_data,
    kf,
    fix_name_value_list,
    regression_covar_base_name,
    r2_best_case,
    state_dict_best_case,
    regression_covar_base_name_best_case,
    fix_name_value_list_best_case,
    state_dict_trial=None,
    n_regression_seeds=5,
):
    r"""Main method of obtaining k-fold cross-validated R^2 statistics for GP surrogate model training trials.
    Args:
        regression_type: name of the employed regression type.
        data_parameter_domain: f3dasm.Domain object indicating the domain of the design parameters.
        regression_input_data: *normalized* and correctly formatted training input data for regressor training purposes.
        regression_output_data: *standardized* and correctly formatted training input data for regressor training purposes.
        kf: KFold object for generating the cross-validation fold indices.
        fix_name_value_list: list of tuples, each containing the name resp. value of the fixed parameter.
        regression_covar_base_name: name of the regression base covariance kernel function.
        r2_best_case: best individual R^2 score found so far.
        state_dict_best_case: the according GP state dictionary.
        regression_covar_base_name_best_case: the according covariance kernel name.
        fix_name_value_list_best_case: the according list of fixed names and values.
        state_dict_trial: (optional) state dictionary for GP training initialization. Defaults to None.
        n_regression_seeds: (optional) number of random restarts of GP training for each fold in the cross-validation.
    Returns:
        r2_best_case: best updated *individual* R^2 score found so far.
        state_dict_best_case: the accordingly updated GP state dictionary.
        regression_covar_base_name_best_case: the accordingly updated covariance kernel name.
        fix_name_value_list_best_case: the accordingly updated list of fixed names and values.
        r2_list: list of R^2 scores obtained across all cross-validation folds and training restarts.
        state_dict_list: the according list of GP state dictionaries.
    """

    data_parameter_domain = f3dasm.make_nd_continuous_domain(
        bounds=data_bounds,
        dimensionality=len(data_bounds),
    )

    r2_list = []
    state_dict_list = []
    if type(regression_input_data) == list:
        d0 = regression_input_data[0]
        d1 = regression_input_data[1]
    else:
        d0 = regression_input_data
        d1 = regression_input_data

    if type(kf) == list:
        iterator = [kf[0].split(d0), kf[1].split(d1)]
    else:
        iterator = [kf.split(d0), kf.split(d1)]

    # Loop over all validation folds and regression seeds to obtain individual R^2 scores and state dictionaries
    for fold, ((train_index_lf, test_index_lf), (train_index_hf, test_index_hf)) in enumerate(zip(*iterator)):
        for regression_seed in range(n_regression_seeds):
            # print('fold = %d, seed = %d' % (fold, regression_seed))
            torch.manual_seed(seed=regression_seed)

            if regression_type == 'Sogpr':
                regression_train_input = regression_input_data[train_index_hf]
                regression_train_output = regression_output_data[train_index_hf]

                regression_test_input = regression_input_data[test_index_hf]
                regression_test_output = regression_output_data[test_index_hf]

                regression_train_data = f3dasm.ExperimentData(
                    design=data_parameter_domain)
                regression_train_data.add_numpy_arrays(
                    input=regression_train_input, output=regression_train_output
                )
            else:
                regression_train_data = []
                for fidelity, (fidelity_input_data, fidelity_output_data) in enumerate(zip(regression_input_data, regression_output_data)):
                    if fidelity == 0:
                        train_index = train_index_lf
                        test_index = test_index_lf
                    else:
                        train_index = train_index_hf
                        test_index = test_index_hf
                    regression_train_input = fidelity_input_data[train_index]
                    regression_train_output = fidelity_output_data[train_index]

                    regression_test_input = fidelity_input_data[test_index]
                    regression_test_output = fidelity_output_data[test_index]

                    fidelity_train_data = f3dasm.ExperimentData(
                        design=data_parameter_domain)
                    fidelity_train_data.add_numpy_arrays(
                        input=regression_train_input, output=regression_train_output
                    )
                    regression_train_data.append(fidelity_train_data)

            regression_covar_base_class = getattr(
                gpytorch.kernels, regression_covar_base_name
            )

            if regression_type in ["Cokgj", "Cokgd"]:
                # Note: no fidelity mixture
                regression_covar = torch.nn.ModuleList([
                    gpytorch.kernels.ScaleKernel(
                        regression_covar_base_class(
                            ard_num_dims=1,
                        )
                    ),
                    gpytorch.kernels.ScaleKernel(
                        regression_covar_base_class(
                            ard_num_dims=1,
                        )
                    ),
                ])
            else:
                regression_covar = gpytorch.kernels.ScaleKernel(
                    regression_covar_base_class(
                        ard_num_dims=1,
                    )
                )

            regression_parameters_class = getattr(
                gpr, regression_type + '_Parameters'
            )
            regression_parameters = regression_parameters_class(
                likelihood=gpytorch.likelihoods.GaussianLikelihood(),
                kernel=regression_covar,
                opt_algo_kwargs=dict(lr=0.1),
                training_iter=150,
                # verbose_training=True,
            )
            regression_class = getattr(gpr, regression_type)
            regressor = regression_class(
                train_data=regression_train_data,
                design=data_parameter_domain,
                parameter=regression_parameters,
            )

            surrogate = regressor.train(
                fix_name_value_list=fix_name_value_list,
                state_dict=state_dict_trial,
            )

            state_dict_list.append(surrogate.model.state_dict())

            test_x = torch.tensor(regression_test_input).to(torch.float32)
            if regression_type in ["Cokgj", "MultitaskGPR"]:
                test_x = [torch.empty(
                    0, regression_test_input.shape[-1]
                ), test_x]

            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                observed_pred = surrogate.predict(test_x=test_x)

            df = gp_metrics(
                exact_y=regression_test_output.flatten(),
                observed_pred=observed_pred,
            )

            # mse = df['2']['mean p-error']
            r2 = df['2']['R^2_p']
            if r2 > r2_best_case:
                # Update overall best case scenario
                r2_best_case = r2
                state_dict_best_case = surrogate.model.state_dict()
                regression_covar_base_name_best_case = regression_covar_base_name
                fix_name_value_list_best_case = fix_name_value_list
            # print(r2)
            r2_list.append(r2)

    return r2_best_case, state_dict_best_case, regression_covar_base_name_best_case, fix_name_value_list_best_case, r2_list, state_dict_list


if __name__ == "__main__":

    regression_type = 'Cokgj'
    n_l = 32
    n_h = 16
    n_splits = min(5, n_h // 2)

    fun_name = 'AlpineN2'
    dimensionality = 1

    if regression_type == 'Sogpr':
        path = '/home/leoguo/GitHub/MFB/studies/_datasets/%dD/%s_seed0' % (
            dimensionality, fun_name)
    else:
        path = [
            '/home/leoguo/GitHub/MFB/studies/_datasets/_lf/%dD/%s_seed0' % (
                dimensionality, fun_name),
            '/home/leoguo/GitHub/MFB/studies/_datasets/%dD/%s_seed0' % (
                dimensionality, fun_name),
        ]

    data_bounds = np.tile([0.0, 1.0], (dimensionality, 1))

    state_dict_path, state_dict = dataset_to_informed_surrogate(
        regression_type=regression_type,
        path=path,
        data_bounds=data_bounds,
        n_h=n_h,
        n_l=n_l,
        n_splits=n_splits,
        n_regression_seeds=1,
    )

    # print(
    #     "%s, fix %s, median r2 = %f" %
    #     (regression_covar_base_name, fix_name_value_list, r2_median)
    # )
