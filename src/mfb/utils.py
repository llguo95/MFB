"""Module containing useful methods for vizualation and score calculation.
"""
#                                                                       Modules
# =============================================================================

# Third-party
import copy
import functools
import SALib
import f3dasm
import gpytorch
from matplotlib import colors
from matplotlib.colors import LogNorm
from mfb.sampling.sobolsequence_torch import SaltelliSequence_torch
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
import torch
import pandas as pd

# Locals
from .sampling import SobolSequence_torch

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


def gp_metrics(exact_y, scaler=None, observed_pred=None, mean=None, test_y=None, return_confidence_ratio=False,):
    """Method to calculate error metrics and scores regarding GPR results.

    Args:
        scaler : object used to scale the GP training output
        exact_y : exact output used as baseline reference
        observed_pred : predictive GP distribution
        mean (optional): mean array provided if observed_pred is unavailable

    Returns:
        metrics_df: pandas.DataFrame containing various scores
    """

    # Build the predictive mean array
    if observed_pred is not None:
        if scaler is None:
            pred_mean = observed_pred.mean.detach().numpy()
        else:
            pred_mean = observed_pred.mean.detach().numpy()
            exact_y = scaler.transform(exact_y.copy()[:, None]).flatten()
            if test_y is not None:
                test_y = scaler.transform(test_y.copy()).flatten()
    else:
        pred_mean = scaler.inverse_transform(mean[:, None]).flatten()

    if test_y is not None:
        # Calculate confidence interval accuracy
        lcb, ucb = observed_pred.confidence_region()
        confidence_ratio = np.sum((test_y - lcb.numpy() > 0) *
                                  (ucb.numpy() - test_y > 0)) / len(test_y)

    # Calculate L1, L2 and L-infinity norms
    l1_norm = np.linalg.norm(exact_y - pred_mean, ord=1)
    l2_norm = np.linalg.norm(exact_y - pred_mean, ord=2)
    max_norm = np.linalg.norm(exact_y - pred_mean, ord=np.inf)

    # Mean Average Error, Mean Square Error
    MAE = l1_norm / len(exact_y)
    MSE = l2_norm ** 2 / len(exact_y)

    # Sample mean, mean average deviation, variance and max. difference
    sample_mean = np.mean(exact_y)
    sample_MAD = np.mean(np.abs(exact_y - sample_mean))
    sample_var = np.var(exact_y)
    sample_max_diff = np.linalg.norm(exact_y - sample_mean, ord=np.inf)

    # Fraction of Moment (e.g. mean, variance) Unexplained
    FMU1 = MAE / sample_MAD
    FMU2 = MSE / sample_var
    FMUinf = max_norm / sample_max_diff

    # Coefficients of determination
    Rsq1, Rsq2, Rsqinf = 1 - FMU1, 1 - FMU2, 1 - FMUinf

    # Combine all computed scores into a pandas.DataFrame
    metrics_array = np.array(
        [
            [l1_norm, l2_norm, max_norm],
            [MAE, MSE, max_norm],
            [sample_MAD, sample_var, sample_max_diff],
            [Rsq1, Rsq2, Rsqinf],
        ]
    )

    metrics_df = pd.DataFrame(
        data=metrics_array,
        columns=['1', '2', 'inf'],
        index=['p-distance', 'mean p-error', 'sample p-deviation', 'R^2_p']
    )

    if return_confidence_ratio:
        return metrics_df, confidence_ratio
    else:
        return metrics_df


####################################
# Code below is under construction #
####################################

def plot_gpr_acquisition(
    dimensionality,
    scaler,
    train_data,
    parameter,
    function,
    iteration,
    samples_bounds,
    surrogate,
    new_x,
    new_obj,
    acquisition,
    plot_outer=False,
):
    acq_dict = {
        'UpperConfidenceBound': 'UCB',
        'ExpectedImprovement': 'LogEI',
        'ProbabilityOfImprovement': 'LogPI',
    }

    if dimensionality == 1:
        if not plt.fignum_exists(iteration + 1):
            fig, axs = plt.subplots(
                nrows=2, ncols=1, figsize=(5, 8), sharex=True, num=iteration + 1)
        else:
            fig = plt.figure(iteration + 1)
            axs = fig.get_axes()
        x_plot = torch.linspace(
            samples_bounds[0, 0], samples_bounds[0, 1], 100)[:, None]

        if surrogate is not None:
            observed_pred_plot = surrogate.predict(
                x_plot.to(torch.float32))
            y_plot = observed_pred_plot.mean
            low_plot, high_plot = observed_pred_plot.confidence_region()
            y_plot, low_plot, high_plot = [scaler.inverse_transform(
                o[:, None]).flatten() for o in [y_plot, low_plot, high_plot]]

        ax = axs[0]

        if function is not None:
            if hasattr(function, 'fidelity_functions'):
                function = function.fidelity_functions[1]

            if hasattr(function, 'noise_augmentor'):
                y_plot_exact = function.base_fun(x_plot)
                ax.plot(x_plot, y_plot_exact, 'k--', label='Ground truth')
                window = (y_plot_exact.max() - y_plot_exact.min()) / 10
                ax.set_ylim(
                    [y_plot_exact.min() - window, y_plot_exact.max() + 2 * window])

        if np.allclose(train_data.get_output_data().mean(), 0.):
            train_out = scaler.inverse_transform(train_data.get_output_data())
        else:
            train_out = train_data.get_output_data()

        if plot_outer:
            label_t = 'Training data'
            label_p = 'Pred. mean'
            label_p_ci = 'Pred. CI'
            label_A = 'Acquisition' if acquisition is None else acq_dict[
                acquisition.__class__.__name__]
            label_i = 'New input'
            alpha = 1.
            color = 'red'
        else:
            label_t = ''
            label_p = ''
            label_p_ci = ''
            label_A = 'Acquisition' if acquisition is None else acq_dict[
                acquisition.__class__.__name__]
            label_i = ''
            alpha = .25
            color = 'orange'

        ax.plot(train_data.get_input_data(),
                train_out, 'k.', label=label_t)

        if surrogate is not None:
            p = ax.plot(x_plot, y_plot, label=label_p,
                        alpha=alpha, color=color)

            color = p[0].get_color()
            ax.fill_between(x_plot.flatten(), low_plot,
                            high_plot, alpha=.25 * alpha, color=color, label=label_p_ci)

        # ax.plot(self.test_data.get_input_data(),
        #         self.test_data.get_output_data(), 'kx', alpha=.5, label='Test data')
        # ax.scatter(new_x, new_obj, c='r', label='New data')

        if new_x is not None and new_obj is not None:
            ax.plot(new_x, new_obj, 'ro', label='New data')

        ax.set_title('Iter. %d/%d' %
                     (iteration + 1, parameter.iterations))
        ax.set_box_aspect(1)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        if function is not None:
            ax.legend(loc='upper left')

        ax = axs[1]

        color = None

        if acquisition is not None:
            acq_plot = acquisition(X=x_plot).detach().numpy()
            acq_plot_norm = (acq_plot - acq_plot.mean()) / acq_plot.std()
            acq_window = (acq_plot_norm.max() - acq_plot_norm.min()) / 10

            p = ax.plot(x_plot,
                        acq_plot_norm.T, label=label_A)
            color = p[0].get_color()

        if new_x is not None and acquisition is not None:
            acq_val = acquisition(torch.tensor(new_x)).detach().numpy()
            ax.plot(new_x, (acq_val - acq_plot.mean()) / acq_plot.std(),
                    '^', color=color, label=label_i)

            # ax.set_ylim(
            #     [acq_plot_norm.min() - acq_window, acq_plot_norm.max() + 2 * acq_window])
            # ax.set_ylim([-5, 5])

        ax.set_box_aspect(1)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        if acquisition is not None:
            ax.legend(loc='lower left')

        fig.tight_layout()
        fig.savefig('optimization_histories/%d.svg' % (iteration + 1))


def plot_mf_gpr_acquisition(
    dimensionality,
    scaler,
    train_data,
    parameter,
    function,
    iteration,
    samples_bounds,
    surrogate=None,
    new_x=None,
    new_obj=None,
    acquisition=None,
    plot_outer=False,
):
    acq_dict = {
        'UpperConfidenceBound': 'UCB',
        'ExpectedImprovement': 'LogEI',
        'ProbabilityOfImprovement': 'LogPI',
    }

    if dimensionality == 1:
        if not plt.fignum_exists(iteration + 1):
            fig, axs = plt.subplots(
                nrows=2, ncols=1, figsize=(5, 8), sharex=True, num=iteration + 1)
        else:
            fig = plt.figure(iteration + 1)
            axs = fig.get_axes()
        x_plot = torch.linspace(
            samples_bounds[0, 0], samples_bounds[0, 1], 100)[:, None]

        if surrogate is not None:
            y_plot = []
            high_plot = []
            low_plot = []
            for m, x_plot_mf in enumerate([
                [x_plot.clone(), torch.empty(0, 1)],
                [torch.empty(0, 1), x_plot.clone()],
            ]):
                observed_pred_plot = surrogate.predict(x_plot_mf)
                y_plot_m = observed_pred_plot.mean
                low_plot_m, high_plot_m = observed_pred_plot.confidence_region()
                y_plot_m, low_plot_m, high_plot_m = [scaler[m].inverse_transform(
                    o[:, None]).flatten() for o in [y_plot_m, low_plot_m, high_plot_m]]
                y_plot.append(y_plot_m)
                high_plot.append(high_plot_m)
                low_plot.append(low_plot_m)

        ax = axs[0]

        if function is not None:
            function = function.fidelity_functions[1]

            if hasattr(function, 'noise_augmentor'):
                y_plot_exact = function.base_fun(x_plot)
                ax.plot(x_plot, y_plot_exact, 'k--', label='Ground truth')
                window = (y_plot_exact.max() - y_plot_exact.min()) / 10
                ax.set_ylim(
                    [y_plot_exact.min() - window, y_plot_exact.max() + 2 * window])

        for m in range(2):
            if np.allclose(train_data[m].get_output_data().mean(), 0.):
                train_out = scaler.inverse_transform(
                    train_data[m].get_output_data())
            else:
                train_out = train_data[m].get_output_data()

            if plot_outer:
                label_t = 'Training data'
                label_p = 'Pred. mean'
                label_p_ci = 'Pred. CI'
                label_A = 'Acquisition' if acquisition is None else acq_dict[
                    acquisition.__class__.__name__]
                label_i = 'New input'
                alpha = 1.
            else:
                label_t = ''
                label_p = ''
                label_p_ci = ''
                label_A = 'Acquisition' if acquisition is None else acq_dict[
                    acquisition.__class__.__name__]
                label_i = ''
                alpha = .25

            p = ax.plot(train_data[m].get_input_data(),
                        train_out, '.', label=label_t)
            color = p[0].get_color()

            if surrogate is not None:
                ax.plot(x_plot, y_plot[m], label=label_p,
                        alpha=alpha, color=color)

                ax.fill_between(x_plot.flatten(), low_plot[m],
                                high_plot[m], alpha=.25 * alpha, color=color, label=label_p_ci)

        if new_x is not None and new_obj is not None:
            ax.plot(new_x, new_obj, 'ro', label='New data')

        ax.set_title('Iter. %d/%d' %
                     (iteration + 1, parameter.iterations))
        ax.set_box_aspect(1)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        if function is not None:
            ax.legend(loc='upper left')

        ax = axs[1]

        color = None

        if acquisition is not None:
            acq_plot = acquisition(X=x_plot).detach().numpy()
            acq_plot_norm = (acq_plot - acq_plot.mean()) / acq_plot.std()
            acq_window = (acq_plot_norm.max() - acq_plot_norm.min()) / 10

            p = ax.plot(x_plot,
                        acq_plot_norm.T, label=label_A)
            color = p[0].get_color()

        if new_x is not None and acquisition is not None:
            acq_val = acquisition(torch.tensor(new_x)).detach().numpy()
            ax.plot(new_x, (acq_val - acq_plot.mean()) / acq_plot.std(),
                    '^', color=color, label=label_i)

        ax.set_box_aspect(1)
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        if acquisition is not None:
            ax.legend(loc='lower left')

        fig.tight_layout()
        fig.savefig('optimization_histories/%d.svg' % (iteration + 1))


def plot_gpr_legacy(
    test_x,
    observed_pred:
        gpytorch.distributions.multivariate_normal.MultivariateNormal =
    None,
    scaler: StandardScaler = None,
    exact_y=None,
    train_x=None,
    train_y=None,
    savefig=False,
    color='b',
    acquisition=None,
    fid=None,
    axs=None,
    plot_name=None,
):
    """Method to plot 1D or 2D Gaussian process regression results.

    Args:
        test_x : input points to visualize the gpr results at
        observed_pred (MultivariateNormal): predictive distribution (optional)
        scaler (StandardScaler, optional): scaler used to scale output data
        exact_y : exact outputs at test_x (optional)
        train_x : gp training input data (optional)
        train_y : gp training output data (optional)
        savefig (bool, optional): saves the rendered visualization
        color (str, optional): (1D only) the color used for
            the output points / curves
        acquisition :
        fid (int, optional) :
        axs : figure axes to visualize in
        plot_name (str, optional): name of the figure,
            doubling as file save name
    """

    if type(axs) is np.ndarray:
        ax = axs[0]
    elif axs is None:
        f, ax = plt.subplots(1, 1)
    else:
        ax = axs

    if observed_pred is not None:
        with torch.no_grad():
            # Initialize plot
            # f, ax = plt.subplots(1, 1, num='gp')#, figsize=(4, 3))
            # plt.figure(num='gp')

            if scaler is not None:
                # Get upper and lower confidence bounds
                lower, upper = [torch.tensor(
                    scaler.inverse_transform(confbound.numpy(
                    )[:, None]).flatten())
                    for confbound in observed_pred.confidence_region()]
            else:
                lower, upper = [
                    confbound
                    for confbound in observed_pred.confidence_region()]
            # lower, upper = observed_pred.confidence_region()

        if scaler is not None:
            # Plot predictive means as blue line
            ax.plot(test_x, scaler.inverse_transform(
                observed_pred.mean.detach().numpy()[:, None]).flatten(),
                color=color, label='Pred. mean',)
        else:
            # Plot predictive means as blue line
            ax.plot(test_x, observed_pred.mean,
                    color=color, label='Pred. mean',)

        # Shade between the lower and upper confidence bounds
        ax.fill_between(test_x, lower.numpy(), upper.numpy(),
                        alpha=0.25, color=color, label='Pred. confidence')
        # ax.set_ylim([-3, 3])

    if exact_y is not None:
        # Plot ground truth as black dashed line
        ax.plot(test_x, exact_y, '--', color=color,
                linewidth=.5, label='Ground truth')

    if not (train_x is None or train_y is None):
        # Plot training data as black stars
        ax.plot(train_x.numpy(), train_y.numpy(), '*',
                color=color, label='Observed data')
        ax.legend(['Ground truth', 'Low-fidelity data',
                   'High-fidelity data', 'Pred. mean', 'Pred. confidence'])
        # ax.legend(fontsize=7)
    else:
        ax.legend(['Ground truth', 'Pred. mean', 'Pred. confidence'])

    if savefig:
        plt.tight_layout()
        if plot_name is None:
            plt.savefig('regression result.png')
        else:
            plt.savefig(plot_name + '.png')

    if acquisition is not None:
        fid_name = ['Low fidelity', 'High fidelity']

        acq_plot = torch.tensor(
            [acquisition(x[:, None], fid=fid) for x in test_x[:, None]])
        plt.plot(test_x[np.argmax(acq_plot)],
                 acq_plot[np.argmax(acq_plot)], '*', color=color)

        axs[1].plot(test_x, acq_plot, color=color, label=fid_name[fid])
        axs[1].legend()


def rsetattr(obj, attr, val):
    pre, _, post = attr.rpartition('.')
    return setattr(rgetattr(obj, pre) if pre else obj, post, val)


def rgetattr(obj, attr, *args):
    def _getattr(obj, attr):
        return getattr(obj, attr, *args)
    return functools.reduce(_getattr, [obj] + attr.split('.'))


def plot_mll(model, train_x, train_y, ssa=True,):

    state_dict = model.state_dict()

    data_dimensionality = len(list(model.parameters()))
    data_bounds = np.tile([-5., 5.], (data_dimensionality, 1))

    data_parameter_domain = f3dasm.make_nd_continuous_domain(
        bounds=data_bounds,
        dimensionality=data_dimensionality,
    )

    sampler = SaltelliSequence_torch(
        design=data_parameter_domain, seed=0
    )

    numsamples = data_dimensionality + 2
    while numsamples < 500:
        numsamples *= 2

    samples = sampler.get_samples(numsamples=numsamples)

    sobol_input = samples.get_input_data().values

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(
        model.likelihood, model)

    model_parameter_names = [name for (name, _) in model.named_parameters()]
    model_parameter_shapes = [
        parameter.shape for parameter in model.parameters()]

    sobol_output = []
    for model_parameter_vector in sobol_input:
        for name, value, shape in zip(model_parameter_names, model_parameter_vector, model_parameter_shapes):
            rsetattr(
                model, name, torch.nn.Parameter(
                    torch.tensor(value.reshape(shape))
                )
            )
        sobol_output.append(mll(model.forward(train_x), train_y))

    model.load_state_dict(state_dict)

    sobol_output = torch.tensor(sobol_output).numpy()

    sp = SALib.ProblemSpec({
        'names': model_parameter_names,
        'bounds': data_bounds,
        'outputs': ['y']
    })

    sp.set_samples(sobol_input)
    sp.set_results(sobol_output)

    sp.analyze_sobol(calc_second_order=False)

    sensitive_dim = np.argsort(sp.analysis['ST'])[-1]
    sensitive_name = model_parameter_names[sensitive_dim]
    sensitive_shape = model_parameter_shapes[sensitive_dim]
    sensitive_base_value = dict(model.named_parameters())[
        sensitive_name].item()

    other_dims = np.argsort(sp.analysis['ST'])[:-1]
    other_names = [model_parameter_names[k] for k in other_dims]
    other_shapes = [model_parameter_shapes[k] for k in other_dims]

    x_plot = np.linspace(sensitive_base_value - 5,
                         sensitive_base_value + 5, 20)

    fig, axs = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(4, 6))

    for i, (other_name, other_shape) in enumerate(zip(other_names, other_shapes)):
        ax = axs[i]

        other_base_value = dict(model.named_parameters())[
            other_name].item()

        y_plot = np.linspace(other_base_value - 5, other_base_value + 5, 20)
        xy_plot = np.meshgrid(x_plot, y_plot)
        xy_plot_list = np.vstack(xy_plot).reshape(2, -1).T

        z_plot_list = []
        for model_parameter_vector in xy_plot_list:
            for name, shape, value in zip([sensitive_name, other_name], [sensitive_shape, other_shape], model_parameter_vector):
                rsetattr(
                    model, name, torch.nn.Parameter(
                        torch.tensor(value.reshape(shape))
                    )
                )
            z_plot_list.append(mll(model.forward(train_x), train_y))

        mll_array = torch.tensor(z_plot_list).numpy()
        z_plot_list = np.log(-mll_array + mll_array.max() + 1e-6)
        z_plot = z_plot_list.reshape(xy_plot[0].shape)

        c = ax.contourf(x_plot, y_plot, z_plot, levels=25,)
        ax.contour(x_plot, y_plot, z_plot, levels=25,
                   colors='k', linewidths=.25)
        if i == 1:
            ax.set_xlabel('%s (scaled)' % sensitive_name.split('_')[-1])
        ax.set_ylabel('%s (scaled)' % other_name.split('_')[-1])
        fig.colorbar(c, ax=ax)

        model.load_state_dict(state_dict)

        ax.scatter(x=sensitive_base_value, y=other_base_value,
                   marker='*', color='red')

    fig.tight_layout()


def plot_mll_legacy(model, train_x, train_y_scaled, regression_type):

    # TODO: add possibility to plot other parameters together

    # "Loss" for GPs - the marginal log likelihood
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(
        model.likelihood, model)

    noise_name_param_list = [(name, param, constraint) for (
        name, param, constraint) in model.named_parameters_and_constraints() if 'raw_noise' in name]
    lengthscale_name_param_list = [(name, param, constraint) for (
        name, param, constraint) in model.named_parameters_and_constraints() if 'raw_lengthscale' in name]

    fig, axs = plt.subplots(
        ncols=len(noise_name_param_list),
        nrows=len(lengthscale_name_param_list),
        figsize=(4.5 * len(noise_name_param_list), 4.5 *
                 len(lengthscale_name_param_list)),
    )

    model.train()
    model.likelihood.train()
    window_noise = 50
    window_ls = 5

    nmll_contourfs = []
    for i, (noise_name, noise_value, noise_constraint) in enumerate(noise_name_param_list):
        for j, (ls_name, ls_value, ls_constraint) in enumerate(lengthscale_name_param_list):
            print(i, j)
            noise_axis = torch.linspace(
                noise_value.item() - window_noise, noise_value.item() + window_noise, 10
            )
            noise_axis_plot = noise_constraint.transform(noise_axis)

            # noise_value_plot = noise_constraint.transform(noise_value)
            # noise_axis_plot = noise_value_plot * torch.logspace(-.01, .01, 30)
            # noise_axis = noise_constraint.inverse_transform(noise_axis_plot)

            ls_axis = torch.linspace(
                ls_value.item() - window_ls, ls_value.item() + window_ls, 10
            )
            ls_axis_plot = ls_constraint.transform(ls_axis)

            # ls_value_plot = ls_constraint.transform(ls_value)
            # ls_axis_plot = ls_value_plot * torch.logspace(-1, 1, 30)
            # ls_axis = ls_constraint.inverse_transform(ls_axis_plot)

            noise_ls_grid = torch.meshgrid(noise_axis, ls_axis, indexing="ij")
            noise_ls_grid_plot = torch.meshgrid(
                noise_axis_plot, ls_axis_plot, indexing="ij")
            noise_ls_list = torch.stack(noise_ls_grid).reshape(2, -1).T

            nmll_list = []
            for noise_el, ls_el in noise_ls_list:
                rsetattr(model, noise_name, torch.nn.Parameter(
                    noise_el.reshape(noise_value.shape)))
                rsetattr(model, ls_name, torch.nn.Parameter(
                    ls_el.reshape(ls_value.shape)))

                if type(train_y_scaled) is list:
                    train_y = torch.cat(train_y_scaled)
                else:
                    train_y = train_y_scaled

                nmll_value = -mll(model.forward(train_x), train_y)
                # print(noise_el.item(), ls_el.item(), mll_value.item())
                nmll_list.append(nmll_value)

            rsetattr(model, noise_name, noise_value)
            rsetattr(model, ls_name, ls_value)

            nmll_list_tensor = torch.tensor(nmll_list)
            nmll_grid = nmll_list_tensor.reshape(
                noise_ls_grid[0].shape)  # - nmll_list_tensor.min() + 1e-6
            # vmin, vmax = nmll_grid.min(), nmll_grid.max()
            # level = np.logspace(np.log10(vmin), np.log10(vmax), num=100)
            # level_c = np.logspace(np.log10(vmin), np.log10(vmax), num=20)

            if regression_type == 'Sogpr':
                ax = axs
                xlabel = 'noise'
                ylabel = 'lengthscale'
            elif regression_type == 'MultitaskGPR':
                ax = axs[i]
                xlabel = 'noise_%s' % ['lf', 'hf', 'total'][i]
                ylabel = 'lengthscale_hf'
            else:
                ax = axs[j, i]
                xlabel = 'noise_%s' % ['lf', 'hf', 'total'][i]
                ylabel = 'lengthscale_%s' % ['lf', 'hf'][j]

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            noise_ls_contourf = ax.contourf(
                noise_ls_grid_plot[0],
                noise_ls_grid_plot[1],
                nmll_grid,
                # levels=level,
                levels=100,
                # norm=LogNorm(vmin=vmin, vmax=vmax),
                cmap='RdBu_r'
            )
            nmll_contourfs.append(noise_ls_contourf)
            noise_ls_contour = ax.contour(
                noise_ls_grid_plot[0],
                noise_ls_grid_plot[1],
                nmll_grid,
                levels=20,
                # norm=LogNorm(vmin=vmin, vmax=vmax),
                colors='k',
                linewidths=.25,
            )
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.scatter(
                noise_constraint.transform(noise_value).detach().numpy(),
                ls_constraint.transform(ls_value).detach().numpy(),
                color='red',
                marker='*'
            )
            ax.clabel(noise_ls_contour, inline=True, fontsize=8)
    vmin = min(cf.get_array().min() for cf in nmll_contourfs)
    vmax = max(cf.get_array().max() for cf in nmll_contourfs)
    # norm = LogNorm(vmin=vmin, vmax=vmax)
    # norm = LogNorm(vmin=1e-3, vmax=vmax - vmin + 1e-3)
    norm = colors.SymLogNorm(vmin=vmin, vmax=vmax,
                             linthresh=3)
    for cf in nmll_contourfs:
        cf.set_norm(norm)
    # fig.colorbar(noise_ls_contourf, ax=axs)
    fig.tight_layout()


def plot_sfbo_gpr(surrogate, function, data, scaler, acq=None,):
    # Get into evaluation (predictive posterior) mode
    surrogate.model.eval()
    surrogate.model.likelihood.eval()

    # # Test points are regularly spaced along [0,1]
    # # Make predictions by feeding model through likelihood
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        test_sampler = SobolSequence_torch(
            design=data.design, seed=0)

        if function.dimensionality == 1:
            test_x = torch.linspace(0, 1, 500)
        else:
            test_x = torch.tensor(test_sampler.get_samples(
                numsamples=500).get_input_data().values)

    # observed_pred = surrogate.model.likelihood(surrogate.model(test_x))
        observed_pred = surrogate.predict(test_x)
        exact_y = function(test_x.numpy()[:, None])

    surrogate.plot_gpr(
        test_x=test_x, scaler=scaler, exact_y=exact_y,
        observed_pred=observed_pred,
        train_x=torch.tensor(
            data.get_input_data().values),
        train_y=torch.tensor(
            scaler.inverse_transform(
                data.get_output_data().values)
        )
    )

    if acq is not None:
        acq_plot = torch.tensor([acq(x[:, None]) for x in test_x[:, None]])
        plt.figure()
        plt.plot(test_x, acq_plot)


def plot_mfbo_gpr(surrogate, multifidelity_function, data, acq=None,):
    # Get into evaluation (predictive posterior) mode
    surrogate.model.eval()
    surrogate.model.likelihood.eval()

    dim = multifidelity_function.fidelity_functions[0].dimensionality

    for i in range(len(multifidelity_function.fidelity_functions)):
        # # Test points are regularly spaced along [0,1]
        # # Make predictions by feeding model through likelihood
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            test_sampler = SobolSequence_torch(
                design=data[0].design, seed=0)

            if dim == 1:
                test_x = torch.linspace(0, 1, 50)
            else:
                test_x = torch.tensor(test_sampler.get_samples(
                    numsamples=500).get_input_data().values)

    # observed_pred = surrogate.model.likelihood(surrogate.model(test_x))

            if i == 0:
                test_x_pad = [test_x, torch.empty(0, dim)]
            else:
                test_x_pad = [torch.empty(0, dim), test_x]

            observed_pred = surrogate.predict(test_x_pad)
            # exact_y = multifidelity_function.fidelity_functions[i](
            #     test_x.numpy()[:, None]
            # )

        plt.figure(num='gp')
        plt.plot(test_x, observed_pred.mean)
        plt.plot(data[i].get_input_data().values,
                 data[i].get_output_data().values, '*')

        # surrogate.plot_gpr(test_x=test_x, scaler=self.scaler, exact_y=\
        # exact_y, observed_pred=observed_pred,
        # train_x=torch.tensor(self.data.get_input_data().values),
        # train_y=torch.tensor(self.scaler.inverse_transform(self.data.get_output_data().values)))

        if acq is not None:
            acq_plot = torch.tensor([acq(x[:, None], fid=i)
                                    for x in test_x[:, None]])
            index = torch.argmax(acq_plot)
            plt.figure('Acq')
            p = plt.plot(test_x, acq_plot, label='fidelity ' + str(i))
            plt.plot(test_x[index], acq_plot[index], '*',
                     color=p[0].get_color(),
                     label='Max. acquisition at fidelity ' + str(i))

    plt.xlabel('design space')
    plt.ylabel('belief')
    plt.tight_layout()
    plt.legend()


def plot_mf_acq(
        test_x, observed_pred_hf, observed_pred_lf, data, scaler, acquisition
):
    f, axs = plt.subplots(2, 1, num='gp and acq',
                          figsize=(6, 8), sharex='all')
    # self.plot_gpr(surrogate, multifidelity_function, acq=acquisition)

    plot_gpr_legacy(
        test_x=test_x,
        exact_y=None,
        observed_pred=observed_pred_hf,
        train_x=torch.tensor(data[1].get_input_data().values),
        train_y=torch.tensor(scaler.inverse_transform(
            data[1].get_output_data().values)),
        color='b',
        acquisition=acquisition,
        fid=1,
        axs=axs,
        scaler=scaler
    )

    plot_gpr_legacy(
        test_x=test_x,
        exact_y=None,
        observed_pred=observed_pred_lf,
        train_x=torch.tensor(data[0].get_input_data().values),
        train_y=torch.tensor(scaler.inverse_transform(
            data[0].get_output_data().values)),
        color='orange',
        acquisition=acquisition,
        fid=0,
        axs=axs,
        scaler=scaler
    )

    axs[0].set_ylabel('y')
    axs[1].set_xlabel('x')
    axs[1].set_ylabel('acquisition')

    plt.tight_layout()


def plot_iteration(
        function=None, train_data=None, surrogate=None, surrogate_lf=None,
        acquisition=None, scaler: StandardScaler = None, iteration=0, scale_training_data=False, regression_type='Sogpr',
        data_aug_coeff=1.):

    if isinstance(train_data, list):
        dim = train_data[1].get_input_data().shape[-1]
        if not scale_training_data:
            # Single GP visualization
            dim -= 1
    else:
        dim = train_data.get_input_data().shape[-1]

    if dim == 1:
        plot_grid = torch.linspace(0, 1, 150)[:, None]

        if surrogate is None or acquisition is None:
            # fig, ax = plt.subplots(
            #     1, 1, num='Iteration %d' % (iteration + 1))
            fig, ax = plt.subplots(
                1, 1)
        else:
            fig, axs = plt.subplots(
                2, 1, num='Iteration %d' % (iteration + 1), sharex=True)

            ax = axs[0]

        if function is not None:
            ax.set_title(function.name)

        if surrogate is not None:
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                if isinstance(train_data, list):
                    if regression_type == 'MultitaskGPR':
                        # observed_pred_lf = surrogate_lf.predict(
                        #     plot_grid.clone())
                        observed_pred_lf = None
                    elif regression_type == 'Cokgj':
                        observed_pred_lf = surrogate.predict(
                            [plot_grid.clone(), torch.empty(0, dim)]
                        )
                    observed_pred_hf = surrogate.predict(
                        [torch.empty(0, dim), plot_grid.clone()]
                    )
                    observed_pred = [observed_pred_lf, observed_pred_hf]
                else:
                    observed_pred = surrogate.predict(
                        plot_grid, scalers=scaler)

            if isinstance(train_data, list):
                color = ['green', 'blue']
                new_color = ['orange', 'red']
                alpha = [0.25, 1.]

                for fid in [0, 1]:
                    if fid == 0 and regression_type == 'MultitaskGPR':
                        continue
                    mean = observed_pred[fid].mean

                    mean_unscaled = scaler[fid].inverse_transform(
                        observed_pred[fid].mean[:, None]).flatten()

                    lcb, ucb = [scaler[fid].inverse_transform(
                        bound[:, None]).flatten() for bound in observed_pred[fid].confidence_region()]

                    ax.plot(plot_grid, mean_unscaled,
                            color=color[fid], alpha=alpha[fid])
                    ax.fill_between(plot_grid.flatten(), lcb,
                                    ucb, alpha=.25 * alpha[fid], color=color[fid])

                    train_fid_x = train_data[fid].get_input_data().values

                    # if regression_type == 'MultitaskGPR':
                    #     train_x = train_fid_x[:, 1:]
                    # else:
                    train_x = train_fid_x
                    train_y = train_data[fid].get_output_data().values

                    if scale_training_data:
                        train_y = scaler[fid].inverse_transform(train_y.copy())

                    ax.scatter(train_x[:-1], train_y[:-1],
                               marker='*', color=color[fid], alpha=alpha[fid])

                    ax.scatter(train_x[-1], train_y[-1],
                               marker='*', color=new_color[fid])

            else:

                if scale_training_data:
                    mean = scaler.inverse_transform(
                        observed_pred.mean[:, None]).flatten()
                    lcb, ucb = [scaler.inverse_transform(
                        bound[:, None]).flatten() for bound in observed_pred.confidence_region()]
                else:
                    mean = observed_pred.mean
                    lcb, ucb = observed_pred.confidence_region()

                ax.plot(plot_grid, mean)
                ax.fill_between(plot_grid.flatten(), lcb, ucb, alpha=.5)

                train_x = train_data.get_input_data().values
                train_y = train_data.get_output_data().values
                if scale_training_data:
                    # Single GP visualization
                    train_y = scaler.inverse_transform(train_y.copy())
                    last_color = 'k'
                else:
                    last_color = 'k'

                ax.scatter(train_x[:-1], train_y[:-1], marker='*', color='k')

                ax.scatter(train_x[-1], train_y[-1],
                           marker='*', color=last_color)

                # ax.scatter(train_data.get_input_data().iloc[train_data.get_output_data()],
                #            train_data.get_output_data().iloc[-1], marker='*', color='orange')

            if function is not None:

                exact_y = function(plot_grid)
                exact_y_scaled = scaler.transform(exact_y.copy())
                exact_lcb_scaled = exact_y_scaled - \
                    2 * (1 - data_aug_coeff)
                exact_ucb_scaled = exact_y_scaled + \
                    2 * (1 - data_aug_coeff)
                exact_lcb = scaler.inverse_transform(exact_lcb_scaled.copy())
                exact_ucb = scaler.inverse_transform(exact_ucb_scaled.copy())

                ax.plot(plot_grid, function(plot_grid), 'k--')

                if data_aug_coeff != 1.:
                    ax.plot(plot_grid, exact_lcb,
                            'k', linestyle='dotted', alpha=.5)
                    ax.plot(plot_grid, exact_ucb,
                            'k', linestyle='dotted', alpha=.5)

            ax.grid()

        if not (surrogate is None or acquisition is None):
            ax = axs[1]

        if acquisition is not None:
            if 'ImprovementInterpolation' in acquisition.__class__.__name__:
                if isinstance(train_data, list):
                    print(float(acquisition.interpolation_weight))
                    mean_mix = float(acquisition.interpolation_weight) * \
                        observed_pred[1].mean + \
                        float(1 - acquisition.interpolation_weight) * \
                        observed_pred[0].mean

                    ax.plot(plot_grid, -mean_mix, color='k')

                    for fid in [0, 1]:
                        ax.plot(plot_grid, -observed_pred[fid].mean, '--',
                                color=color[fid], label='GP pred. $-\mu$')

                        var = observed_pred[fid].variance
                        var_norm = (var - torch.amin(var)) / \
                            (torch.amax(var) - torch.amin(var))

                        acq_grid = torch.atleast_2d(
                            acquisition(X=plot_grid, fid=fid)
                        )

                        acq_grid_norm = (acq_grid - torch.amin(acq_grid)) / \
                            (torch.amax(acq_grid) - torch.amin(acq_grid))

                        acq_pos = acq_grid + torch.abs(torch.amin(acq_grid))

                        ax.plot(plot_grid, acq_grid.T,
                                label='II', color=color[fid])

                        ax.plot(plot_grid, var, '--', color=color[fid], alpha=.5,
                                label='GP pred. $\sigma^2$')
                else:
                    ax.plot(plot_grid, -mean, '--',
                            color='red', label='GP pred. $-\mu$')

                    var = observed_pred.variance
                    var_norm = (var - torch.amin(var)) / \
                        (torch.amax(var) - torch.amin(var))

                    acq_grid = torch.atleast_2d(
                        acquisition(X=plot_grid)
                    )

                    acq_grid_norm = (acq_grid - torch.amin(acq_grid)) / \
                        (torch.amax(acq_grid) - torch.amin(acq_grid))

                    acq_pos = acq_grid + torch.abs(torch.amin(acq_grid))

                    ax.plot(plot_grid, acq_grid.T,
                            label='II', color='purple')

                    ax.plot(plot_grid, var.abs().sqrt(), '--', color='blue', alpha=.5,
                            label='GP pred. $\sigma^2$')

            else:
                if isinstance(train_data, list):
                    for fid in [0, 1]:
                        for beta in [.1, 1., 10., 100.]:
                            acquisition.beta = torch.tensor(beta)

                            acq_grid = torch.atleast_2d(
                                acquisition(X=plot_grid, fid=fid))

                            acq_grid_norm = (acq_grid - torch.amin(acq_grid)) / \
                                (torch.amax(acq_grid) - torch.amin(acq_grid))

                            acq_pos = acq_grid + \
                                torch.abs(torch.amin(acq_grid))

                            ax.plot(plot_grid, acq_grid.T,
                                    label=r'$\beta$ = %.2f' % beta, alpha=.5)

                else:
                    for beta in [-1., 0, 1.]:
                        acquisition.beta = torch.tensor(beta)

                        acq_grid = torch.atleast_2d(acquisition(X=plot_grid))

                        acq_grid_norm = (acq_grid - torch.amin(acq_grid)) / \
                            (torch.amax(acq_grid) - torch.amin(acq_grid))

                        acq_pos = acq_grid + torch.abs(torch.amin(acq_grid))

                        ax.plot(plot_grid, acq_grid.T.detach().numpy(),
                                label=r'$\beta$ = %.2f' % beta, alpha=.5)

            ax.grid()
            ax.legend()

    elif dim == 2:
        # Under construction
        plot_axis = torch.linspace(0, 1, 40)
        plot_grid = torch.stack(torch.meshgrid(plot_axis, plot_axis))
        plot_array = plot_grid.reshape(plot_grid.shape[0], -1).T

        if surrogate is None or acquisition is None:
            fig, ax = plt.subplots(
                1, 1, num='Iteration %d' % (iteration + 1))
        else:
            fig, axs = plt.subplots(
                2, 1, num='Iteration %d' % (iteration + 1), sharex=True, sharey=True, figsize=(4, 7))

            ax = axs[0]

        if function is not None:
            ax.set_title(function.name)

        if surrogate is not None:
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                if isinstance(train_data, list):
                    observed_pred_lf = surrogate_lf.predict(plot_array.clone())
                    observed_pred_hf = surrogate.predict(
                        [torch.empty(0, dim), plot_array.clone()]
                    )
                    observed_pred = [observed_pred_lf, observed_pred_hf]
                else:
                    observed_pred = surrogate.predict(plot_array.clone())

            if isinstance(train_data, list):
                color = ['green', 'blue']
                new_color = ['orange', 'red']
                alpha = [0.25, 1.]

                for fid in [0, 1]:
                    mean = observed_pred[fid].mean

                    mean_unscaled = scaler[fid].inverse_transform(
                        observed_pred[fid].mean[:, None]).flatten()

                    lcb, ucb = [scaler[fid].inverse_transform(
                        bound[:, None]).flatten() for bound in observed_pred[fid].confidence_region()]

                    ax.plot(plot_grid, mean_unscaled,
                            color=color[fid], alpha=alpha[fid])
                    ax.fill_between(plot_grid.flatten(), lcb,
                                    ucb, alpha=.25 * alpha[fid], color=color[fid])

                    train_fid_x = train_data[fid].get_input_data().values
                    train_x = train_fid_x[:, 1:]
                    train_y = train_data[fid].get_output_data().values

                    ax.scatter(train_x[:-1], train_y[:-1],
                               marker='*', color=color[fid], alpha=alpha[fid])

                    ax.scatter(train_x[-1], train_y[-1],
                               marker='*', color=new_color[fid])

            else:
                mean = observed_pred.mean
                mean_unscaled = scaler.inverse_transform(
                    observed_pred.mean[:, None]).flatten()
                lcb, ucb = [scaler.inverse_transform(
                    bound[:, None]).flatten() for bound in observed_pred.confidence_region()]

                std = (ucb - lcb) / 4

                c = ax.contourf(*plot_grid, mean_unscaled.reshape(
                    plot_grid[0].shape), levels=100)
                c_std = ax.contour(*plot_grid, std.reshape(
                    plot_grid[0].shape), levels=10, cmap='binary', linewidths=.5)
                ax.clabel(c_std, inline=True, fontsize=5)
                fig.colorbar(c, ax=ax)

                train_x = train_data.get_input_data().values
                ax.scatter(train_x[:, 0], train_x[:, 1],
                           marker='*', color='orange')
                if iteration > 0:
                    ax.scatter(train_x[-1, 0], train_x[-1, 1],
                               marker='*', color='red')

                ax.set_aspect(aspect='equal')

                ax = axs[1]

                acq_array = torch.exp(
                    torch.atleast_2d(acquisition(X=plot_array)))

                Z = acq_array.reshape(
                    plot_grid[0].shape).detach().numpy() + 1e-9
                # Z = 1e-5 - Z
                # norm = colors.LogNorm(vmin=Z.min(), vmax=Z.max())
                # c = ax.pcolor(
                c = ax.contourf(
                    *plot_grid,
                    Z,
                    # norm=norm,
                    levels=100,
                    # shading='nearest',
                )

                fig.colorbar(c, ax=ax)

                ax.set_aspect(aspect='equal')

                # train_x = train_data.get_input_data().values
                # train_y = train_data.get_output_data().values

                # ax.scatter(train_x[:-1], train_y[:-1], marker='*', color='k')

                # ax.scatter(train_data.get_input_data().iloc[-1],
                #            train_data.get_output_data().iloc[-1], marker='*', color='r')

            # if function is not None:
            #     ax.plot(plot_grid, function(plot_grid), 'k--')

    plt.tight_layout()
    # plt.savefig('/home/leoguo/GitHub/MFB/studies/multi-fidelity/img/1D_%s_%d.svg' %
    #             (function.name, iteration + 1))

    # plt.savefig(
    #     '/home/leoguo/ownCloud - Leo Guo@surfdrive.surf.nl/Images/bo/1D_%s_%d.svg' %
    #     (function.name, iteration))

    return fig, ax


def plot_ada_input(x, y, threshold, dist_median, new_x_candidates):
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    for i in range(len(y)):
        circ_i = plt.Circle((x[i], y[i]), dist_median /
                            10 ** threshold, color='black', alpha=.15,)

        ax.add_patch(circ_i)

    ax.plot(x, y, 'r.')

    for new_x_index, new_x_candidate in enumerate(new_x_candidates):
        if new_x_index == 0:
            color = 'blue'
            label = 'EI'
        elif new_x_index == 1:
            color = 'green'
            label = 'UCB'
        elif new_x_index == 2:
            color = 'purple'
            label = 'PI'
        ax.plot(new_x_candidate[:, 0],
                new_x_candidate[:, 1], '*', color=color, label=label)

    ax.legend()

    ax.set_xlim([0., 1.])
    ax.set_ylim([0., 1.])
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
