import f3dasm
import mfb
import math
import torch
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
from typing import Any

from sklearn.preprocessing import StandardScaler

import itertools

dim = 1
seed = 123
noisy_data_bool = 0
numsamples = 15
# fun_class = f3dasm.datageneration.Griewank
fun_class = mfb.functions.pybenchfunction.AlpineN2
opt_algo = torch.optim.Adam
opt_algo_kwargs = dict(lr=0.1)
training_iter = 50
mean = gpytorch.means.ZeroMean()

kernels = [
    # gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()),
    gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel()),
    gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel()),
    # gpytorch.kernels.ScaleKernel(gpytorch.kernels.CosineKernel()),
    gpytorch.kernels.ScaleKernel(gpytorch.kernels.PeriodicKernel()),
    gpytorch.kernels.ScaleKernel(gpytorch.kernels.PolynomialKernel(power=3)),
]

n_test = 500

likelihood = gpytorch.likelihoods.GaussianLikelihood()

fun = fun_class(
    dimensionality=dim,
    scale_bounds=np.tile([0.0, 1.0], (dim, 1)),
    offset=False,
)

parameter_DesignSpace: f3dasm.Domain = f3dasm.make_nd_continuous_domain(
    bounds=np.tile([0.0, 1.0], (dim, 1)),
    dimensionality=dim,
)

sampler = f3dasm.sampling.SobolSequence(
    design=parameter_DesignSpace, seed=seed)

train_data = sampler.get_samples(numsamples=numsamples)

output = fun(train_data)

train_x = torch.tensor(train_data.get_input_data().values)
train_y = torch.tensor(
    train_data.get_output_data().values.flatten())

scaler = StandardScaler()
scaler.fit(train_y.numpy()[:, None])
train_y_scaled = torch.tensor(
    scaler.transform(train_y.numpy()[:, None]).flatten())

train_y_scaled += noisy_data_bool * \
    np.random.randn(*train_y_scaled.shape) * math.sqrt(0.04)

train_data.add_output(output=train_y_scaled)

# prior_pred_vals = []
observed_preds = []

kernel_models = []
kernel_indices = []
for i in range(1, len(kernels) + 1):
    for kernel_combo in itertools.combinations(kernels, r=i):
        kernel_models.append(np.sum(kernel_combo))
    for index_combo in itertools.combinations(range(len(kernels)), r=i):
        kernel_indices.append(index_combo)

r2_scores = []

for kernel in kernel_models:

    param = mfb.machinelearning.gpr.Sogpr_Parameters(
        kernel=kernel,
        mean=mean,
        noise_fix=1 - noisy_data_bool,
        opt_algo=opt_algo,
        opt_algo_kwargs=opt_algo_kwargs,
        verbose_training=0,
        training_iter=training_iter,
        likelihood=likelihood,
    )

    regressor = mfb.machinelearning.gpr.Sogpr(
        train_data=train_data,
        design=train_data.design,
        parameter=param,
    )

    surrogate = regressor.train()

    # Get into evaluation (predictive posterior) mode
    surrogate.model.eval()
    surrogate.model.likelihood.eval()

    # prior_pred = gpytorch.distributions.MultivariateNormal(mean=torch.zeros(
    #     numsamples), covariance_matrix=surrogate.model.covar_module(train_x))
    # prior_pred_vals.append(prior_pred.log_prob(value=train_y_scaled).exp())

    # Test points are regularly spaced along [0,1]
    # Make predictions by feeding model through likelihood
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        test_sampler = f3dasm.sampling.SobolSequence(
            design=parameter_DesignSpace, seed=0)

        if dim == 1:
            test_x = torch.linspace(0, 1, n_test)[:, None]
        else:
            test_x = torch.tensor(test_sampler.get_samples(
                numsamples=n_test).get_input_data().values)

        observed_pred = surrogate.predict(test_x)
        observed_preds.append(observed_pred)
        exact_y = fun(test_x.numpy())

    # if dim == 1:
    #     mfb.utils.plot_gpr(
    #         test_x=test_x.flatten(),
    #         scaler=scaler,
    #         exact_y=exact_y,
    #         observed_pred=observed_pred,
    #         train_x=train_x,
    #         train_y=torch.tensor(scaler.inverse_transform(
    #             train_y_scaled.numpy()[:, None]))
    #     )

    # mfb.utils.plot_mll(
    #     model=surrogate.model,
    #     train_x=train_x,
    #     train_y_scaled=train_y_scaled,
    # )

    metrics_df = mfb.utils.gp_metrics(
        scaler=scaler,
        observed_pred=observed_pred,
        exact_y=exact_y.flatten(),
    )

    # print(metrics_df)

    r2_scores.append(max(1e-9, metrics_df['2']['R^2_p']))

# print("prior preds %s" % str(prior_pred_vals))
print([(combi, r2_score)
      for combi, r2_score in zip(kernel_indices, r2_scores)])

scores = -np.log(1 - np.array(r2_scores))
i_totals = []
for i in range(len(kernels)):
    i_total = 0
    for j, index in enumerate(kernel_indices):
        if i in index:
            i_total += scores[j]
    i_totals.append(i_total)

observed_means = torch.stack(
    [observed_pred.mean for observed_pred in observed_preds]
)
observed_vars = torch.stack(
    [observed_pred.variance for observed_pred in observed_preds]
)

# r2_weights = torch.tensor(r2_scores) / torch.sum(torch.tensor(r2_scores))

bma_mean = torch.mean(observed_means, dim=0)
# bma_mean = torch.sum(r2_weights[:, None] * observed_means, axis=0)
bma_var = torch.mean(observed_means ** 2 + observed_vars,
                     dim=0) - bma_mean ** 2
# bma_var = torch.sum(
#     r2_weights[:, None] * (observed_means ** 2 + observed_vars), axis=0
# ) - bma_mean ** 2

bma_lcb, bma_ucb = bma_mean - 2 * \
    np.sqrt(np.abs(bma_var.detach().numpy())), bma_mean + \
    2 * np.sqrt(np.abs(bma_var.detach().numpy()))

metrics_df = mfb.utils.gp_metrics(
    scaler=scaler,
    mean=bma_mean,
    exact_y=exact_y.flatten(),
)
# print(metrics_df)

bma_mean_unscaled = scaler.inverse_transform(
    bma_mean.detach().numpy()[:, None]).flatten()

bma_lcb_unscaled, bma_ucb_unscaled = [scaler.inverse_transform(
    bma_bound[:, None]).flatten() for bma_bound in [bma_lcb, bma_ucb]]

# fig, ax = plt.subplots(1, 1, num='ppd')
# plt.plot(test_x.detach().numpy(), bma_mean_unscaled)
# plt.fill_between(test_x.detach().numpy().flatten(),
#                  bma_lcb_unscaled, bma_ucb_unscaled, alpha=.4)
# plt.scatter(train_x, scaler.inverse_transform(train_y_scaled[:, None]))
# plt.tight_layout()

# plt.show()
