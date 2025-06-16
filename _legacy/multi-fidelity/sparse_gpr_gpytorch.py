import f3dasm
import mfb
import math
import torch
import gpytorch
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from typing import Any

from sklearn.preprocessing import StandardScaler

import time

###

dim = 15
seed = 123
noisy_data_bool = 0
numsamples = 1000
# fun_class = f3dasm.datageneration.Schwefel
fun_class = mfb.functions.pybenchfunction.AlpineN2
opt_algo = torch.optim.Adam
opt_algo_kwargs = dict(lr=0.1)
training_iter = 50
mean = gpytorch.means.ZeroMean()
base_kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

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

train_data.add_output(output=fun(train_data))

train_x = torch.tensor(train_data.get_input_data().values)

kernel = gpytorch.kernels.InducingPointKernel(
    base_kernel=base_kernel,
    inducing_points=train_x[:10, :].clone(),
    likelihood=likelihood,
)

train_y = torch.tensor(train_data.get_output_data().values.flatten())

scaler = StandardScaler()
scaler.fit(train_y.numpy()[:, None])
train_y_scaled = torch.tensor(
    scaler.transform(train_y.numpy()[:, None]).flatten())

train_y_scaled += noisy_data_bool * \
    np.random.randn(*train_y_scaled.shape) * math.sqrt(0.04)

train_data.add_output(output=train_y_scaled)

###

param = mfb.machinelearning.gpr.Sogpr_Parameters(
    kernel=kernel,
    mean=mean,
    noise_fix=1 - noisy_data_bool,
    opt_algo=opt_algo,
    opt_algo_kwargs=opt_algo_kwargs,
    verbose_training=1,
    training_iter=training_iter,
    likelihood=likelihood,
)

regressor = mfb.machinelearning.gpr.Sogpr(
    train_data=train_data,
    design=train_data.design,
    parameter=param,
)

start = time.time()
surrogate = regressor.train()
stop = time.time()
print(stop - start)

###

# Get into evaluation (predictive posterior) mode
surrogate.model.eval()
surrogate.model.likelihood.eval()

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

    observed_pred = surrogate.predict(test_x)
    exact_y = fun(test_x.numpy())

###

if dim == 1:
    mfb.utils.plot_gpr_legacy(
        test_x=test_x.flatten(),
        scaler=scaler,
        exact_y=exact_y,
        observed_pred=observed_pred,
        train_x=train_x,
        train_y=torch.tensor(scaler.inverse_transform(
            train_y_scaled.numpy()[:, None]))
    )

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

print()
print(metrics_df)

plt.show()
