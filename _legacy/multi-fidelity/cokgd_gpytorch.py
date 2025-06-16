import f3dasm
import math
import torch
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
from typing import Any

import mfb

from sklearn.preprocessing import StandardScaler

from f3dasm.design import ExperimentData

from mfb.functions.fidelity_augmentors import NoiseInterpolator, Scale, NoisyBaseFun, BiasedBaseFun

###

dim = 1
seed = 123
noisy_data_bool = 1
n_test = 100
train_data_supplied = 0

mean_module_list = torch.nn.ModuleList([
    gpytorch.means.ZeroMean(),
    gpytorch.means.ZeroMean()
])

covar_module_list = torch.nn.ModuleList([
    gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()),
    gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()),
])

base_fun = f3dasm.datageneration.HappyCat(
    dimensionality=dim,
    scale_bounds=np.tile([0.0, 1.0], (dim, 1)),
    offset=False,
)


def scale_factor(input_row: np.ndarray) -> np.ndarray:
    res = 3. * input_row - 1.
    return res


noise_augmentor = NoiseInterpolator(noise_var=1., aug_coeff=0.8)
scale_augmentor = Scale(scale_factor=scale_factor, aug_coeff=0.75)

aug_fun = NoisyBaseFun(
    seed=seed,
    dimensionality=dim,
    base_fun=base_fun,
    noise_augmentor=noise_augmentor,
)

# aug_fun = BiasedBaseFun(
#     seed=seed,
#     dimensionality=dim,
#     base_fun=base_fun,
#     scale_augmentor=scale_augmentor,
# )

###

fids = [0.5, 1.0]
samp_nos = [32, 4]

funs = []
train_x_list = []
train_y_scaled_list = []
mf_design_space = []
mf_sampler = []
mf_train_data = []

for fid_no, (fid, samp_no) in enumerate(zip(fids, samp_nos)):

    if fid_no == 0:
        fun = aug_fun
    else:
        fun = base_fun

    parameter_DesignSpace = f3dasm.make_nd_continuous_domain(
        bounds=np.tile([0.0, 1.0], (dim, 1)),
        dimensionality=dim,
    )

    sampler = f3dasm.sampling.SobolSequence(
        design=parameter_DesignSpace, seed=seed)

    if train_data_supplied:
        train_data = ExperimentData(design=parameter_DesignSpace)

        if fid_no == 0:
            input_array = np.linspace(0, 1, 11)[:, None]
        else:
            input_array = np.array([0., 0.4, 0.6, 1.])[:, None]

        train_data.add_numpy_arrays(
            input_rows=input_array,
            output_rows=np.full_like(input_array, np.nan)
        )
    else:
        train_data = sampler.get_samples(numsamples=samp_no)

    train_data.add_output(fun(train_data.get_input_data().values))

    train_x = torch.tensor(train_data.get_input_data().values)
    train_y = torch.tensor(train_data.get_output_data().values.flatten())

    train_x_list.append(train_x)

    # Scaling the output
    if fid_no == 0:
        scaler = StandardScaler()
        scaler.fit(train_y.numpy()[:, None])
    train_y_scaled = torch.tensor(
        scaler.transform(train_y.numpy()[:, None]).flatten())

    train_y_scaled_list.append(train_y_scaled)

    train_data.add_output(output=train_y_scaled)

    funs.append(fun)
    mf_design_space.append(parameter_DesignSpace)
    mf_sampler.append(sampler)
    mf_train_data.append(train_data)

###

surrogates = []
for fidelity in range(2):
    param = mfb.machinelearning.gpr.Sogpr_Parameters(
        likelihood=gpytorch.likelihoods.GaussianLikelihood(),
        kernel=covar_module_list[fidelity],
        mean=mean_module_list[fidelity],
        noise_fix=fidelity,
        opt_algo=torch.optim.Adam,
        opt_algo_kwargs=dict(lr=0.1),
        verbose_training=1,
        training_iter=150,
    )

    regressor = mfb.machinelearning.gpr.Sogpr(
        train_data=mf_train_data[fidelity],
        design=train_data.design,
        parameter=param,
    )

    surrogate = regressor.train()
    surrogates.append(surrogate)

###

# Get into evaluation (predictive posterior) mode
surrogates[0].model.eval()
surrogates[0].model.likelihood.eval()

# # Test points are regularly spaced along [0,1]
# # Make predictions by feeding model through likelihood
with torch.no_grad(), gpytorch.settings.fast_pred_var():
    test_sampler = f3dasm.sampling.SobolSequence(
        design=parameter_DesignSpace, seed=0)

    if dim == 1:
        test_x = torch.linspace(0, 1, n_test)[:, None]
    else:
        test_x = torch.tensor(test_sampler.get_samples(
            numsamples=n_test).get_input_data().values)
    observed_pred_lf = surrogates[0].predict(test_x)
    exact_y = base_fun(test_x.numpy())

mean_lf, covar_lf = observed_pred_lf.mean, observed_pred_lf.covariance_matrix

# Get into evaluation (predictive posterior) mode
surrogates[1].model.eval()
surrogates[1].model.likelihood.eval()

with torch.no_grad(), gpytorch.settings.fast_pred_var():
    observed_pred_hf = surrogates[1].predict(test_x)

mean_hf, covar_hf = observed_pred_hf.mean, observed_pred_hf.covariance_matrix

rho = 1.
train_x_lf = torch.tensor(mf_train_data[0].get_input_data().values)
train_y_lf = torch.tensor(mf_train_data[0].get_output_data().values)
train_x_hf = torch.tensor(mf_train_data[1].get_input_data().values)
train_y_hf = torch.tensor(mf_train_data[1].get_output_data().values)
covar_module = covar_module_list[1]

mean_hf_corrected = rho * mean_lf + \
    torch.matmul(
        covar_module(test_x, train_x_hf).float(),
        torch.linalg.solve(covar_module(train_x_hf, train_x_hf),
                           train_y_hf - rho * train_y_lf[:len(train_x_hf)]).float()
    ).flatten()

covar_hf_corrected = rho ** 2 * covar_lf + covar_module(test_x, test_x).float() + \
    torch.matmul(
        covar_module(test_x, train_x_hf).float(),
        torch.linalg.solve(covar_module(train_x_hf, train_x_hf).evaluate(
        ), covar_module(train_x_hf, test_x).evaluate()).float()
)

observed_pred_hf_corrected = gpytorch.distributions.MultivariateNormal(
    mean=mean_hf_corrected, covariance_matrix=covar_hf_corrected)

if dim == 1:
    mfb.utils.plot_gpr_legacy(
        test_x=test_x.flatten(),
        scaler=scaler,
        exact_y=exact_y,
        observed_pred=observed_pred_lf,
        train_x=train_x_lf,
        train_y=torch.tensor(scaler.inverse_transform(train_y_lf.numpy()))
    )

    mfb.utils.plot_gpr_legacy(
        test_x=test_x.flatten(),
        scaler=scaler,
        exact_y=exact_y,
        observed_pred=observed_pred_hf,
        train_x=train_x_hf,
        train_y=torch.tensor(scaler.inverse_transform(train_y_hf.numpy()))
    )

    mfb.utils.plot_gpr_legacy(
        test_x=test_x.flatten(),
        scaler=scaler,
        exact_y=exact_y,
        observed_pred=observed_pred_hf_corrected,
        train_x=train_x_hf,
        train_y=torch.tensor(scaler.inverse_transform(train_y_hf.numpy()))
    )
    # plt.figure()
    # plt.plot(
    #     test_x,
    #     exact_y, 'k--'
    #     )
    # plt.plot(
    #     test_x,
    #     scaler.inverse_transform(mean_hf_corrected.detach().numpy()[:, None])
    #     )
    # plt.plot(
    #     train_x_hf,
    #     scaler.inverse_transform(train_y_hf.numpy()), '*'
    # )

metrics_df_hf = mfb.utils.gp_metrics(
    scaler=scaler,
    observed_pred=observed_pred_hf,
    exact_y=exact_y.flatten(),
)

metrics_df_hf_corrected = mfb.utils.gp_metrics(
    scaler=scaler,
    observed_pred=observed_pred_hf_corrected,
    # mean=mean_hf_corrected.detach().numpy(),
    exact_y=exact_y.flatten(),
)

print()
print(metrics_df_hf)
print(metrics_df_hf_corrected)

# plt.plot(test_x, exact_y, 'k--')
# plt.plot(test_x, mean_hf)
# plt.plot(test_x, mean_hf_corrected.detach().numpy())

plt.show()
