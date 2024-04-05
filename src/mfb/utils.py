"""Module containing useful methods for vizualation and score calculation.
"""
#                                                                       Modules
# =============================================================================

# Third-party
import functools
import gpytorch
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


def plot_gpr(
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


def plot_mll(model, train_x, train_y_scaled, regression_type):

    # TODO: add possibility to plot other parameters together

    # "Loss" for GPs - the marginal log likelihood
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(
        model.likelihood, model)

    opt_pars = [
        torch.tensor(model.likelihood.noise.item()),
        torch.tensor(model.covar_module.outputscale.item()),
        torch.tensor(
            model.covar_module.base_kernel.lengthscale.item())
    ]

    # print()
    # for i, (name, _) in enumerate(self.model.named_parameters()):
    #     print(name, opt_pars[i].item())

    model.train()
    model.likelihood.train()

    # noise_level = torch.logspace(torch.log10(
    #     opt_pars[0]) - 0.1, torch.log10(opt_pars[0]) + 0.1, steps=30)
    amp_scale = torch.logspace(torch.log10(
        opt_pars[1]) - 0.5, torch.log10(opt_pars[1]) + 0.5, steps=30)
    length_scale = torch.logspace(torch.log10(
        opt_pars[2]) - 0.5, torch.log10(opt_pars[2]) + 0.5, steps=30)

    # length_scale_grid, noise_scale_grid =
    # torch.meshgrid(length_scale, noise_level)
    length_scale_grid, amp_scale_grid = torch.meshgrid(
        length_scale, amp_scale)

    mll_plot_list = []
    # for scale, noise in zip(length_scale_grid.ravel(),
    # noise_scale_grid.ravel()):
    for scale, amp in zip(
        length_scale_grid.ravel(), amp_scale_grid.ravel()
    ):
        model.covar_module.base_kernel.lengthscale = scale
        # model.likelihood.noise = noise
        model.covar_module.outputscale = amp
        mll_plot_list.append(mll(model(train_x), train_y_scaled))

    mll_plot = torch.tensor(mll_plot_list).reshape(length_scale_grid.shape)
    mll_plot -= max(0, np.abs(np.amax(mll_plot.numpy()))) + 1e-3

    plot_min = [z for z in zip(length_scale_grid.ravel(
    ), amp_scale_grid.ravel())][np.argmax(mll_plot)]

    from matplotlib.colors import LogNorm
    vmin, vmax = (-mll_plot).min(), (-mll_plot).max()
    level = np.logspace(np.log10(vmin), np.log10(vmax), num=50)

    plt.figure()
    plt.contourf(
        length_scale_grid.numpy(),
        # noise_scale_grid.numpy(),
        amp_scale_grid.numpy(),
        -mll_plot.numpy(),
        # levels=250,
        levels=level,
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    plt.colorbar()
    # cs = plt.contour(
    #     length_scale_grid.numpy(),
    #     # noise_scale_grid.numpy(),
    #     amp_scale_grid.numpy(),
    #     -mll_plot.numpy(),
    #     # levels=250,
    #     levels=level,
    #     norm=LogNorm(vmin=vmin, vmax=vmax),
    #     colors='black',
    #     linewidths=.3,
    # )
    # plt.clabel(cs, cs.levels[::5], inline=1, fontsize=10)
    plt.plot(opt_pars[2], opt_pars[1], '.',
             color='white', label='Located optimum')
    plt.plot(plot_min[0], plot_min[1], 'r*', label='Optimum in range')
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Length-scale")
    # plt.ylabel("Noise-level")
    plt.ylabel("Output-scale")
    plt.title("Negative marginal log likelihood")
    plt.legend()
    plt.tight_layout()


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

    plot_gpr(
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

    plot_gpr(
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
        acquisition=None, scaler=None, iteration=0, scale_training_data=False, regression_type='Sogpr',):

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
            fig, ax = plt.subplots(
                1, 1, num='Iteration %d' % (iteration + 1))
        else:
            fig, axs = plt.subplots(
                2, 1, num='Iteration %d' % (iteration + 1), sharex=True)

            ax = axs[0]

        if function is not None:
            ax.set_title(function.name)

        if surrogate is not None:
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                if isinstance(train_data, list) and regression_type == 'MultitaskGPR':
                    observed_pred_lf = surrogate_lf.predict(plot_grid.clone())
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

                    if regression_type == 'MultitaskGPR':
                        train_x = train_fid_x[:, 1:]
                    else:
                        train_x = train_fid_x
                    train_y = train_data[fid].get_output_data().values

                    if scale_training_data:
                        train_y = scaler[fid].inverse_transform(train_y.copy())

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

                ax.plot(plot_grid, mean_unscaled)
                ax.fill_between(plot_grid.flatten(), lcb, ucb, alpha=.5)

                train_x = train_data.get_input_data().values
                train_y = train_data.get_output_data().values
                if scale_training_data:
                    # Single GP visualization
                    train_y = scaler.inverse_transform(train_y.copy())
                    last_color = 'k'
                else:
                    last_color = 'r'

                ax.scatter(train_x[:-1], train_y[:-1], marker='*', color='k')

                ax.scatter(train_x[-1], train_y[-1],
                           marker='*', color=last_color)

                # ax.scatter(train_data.get_input_data().iloc[train_data.get_output_data()],
                #            train_data.get_output_data().iloc[-1], marker='*', color='orange')

            if function is not None:
                ax.plot(plot_grid, function(plot_grid), 'k--')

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
