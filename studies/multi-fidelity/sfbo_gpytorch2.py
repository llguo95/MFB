import numpy as np
from matplotlib import pyplot as plt

import f3dasm
from f3dasm.design import ExperimentData

import mfb

import gpytorch
import torch

# reg parameters

dim = 1
seed = 123
noisy_data_bool = 1
numsamples = 5
# fun_class = f3dasm.datageneration.functions.Schwefel
fun_class = mfb.functions.pybenchfunction.AlpineN2
training_iter = 150
kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()) \
    # + gpytorch.kernels.ScaleKernel(gpytorch.kernels.CosineKernel())


reg_parameters = mfb.machinelearning.gpr.Sogpr_Parameters(
    likelihood=gpytorch.likelihoods.GaussianLikelihood(),
    kernel=kernel,
    noise_fix=1 - noisy_data_bool,
    training_iter=training_iter,
    opt_algo=torch.optim.Adam,
    opt_algo_kwargs=dict(lr=0.1),
    verbose_training=0,
)

# opt parameters

iterations = 15

###

fun = fun_class(
    dimensionality=dim,
    scale_bounds=np.tile([0.0, 1.0], (dim, 1)),
    offset=False,
)

noise_augmentor = mfb.functions.fidelity_augmentors.NoiseInterpolator(
    noise_var=1.,
    aug_coeff=.5,
)

noisy_fun = mfb.functions.fidelity_augmentors.NoisyBaseFun(
    seed=seed,
    base_fun=fun,
    noise_augmentor=noise_augmentor,
)

if noisy_data_bool:
    fun = noisy_fun

domain = f3dasm.make_nd_continuous_domain(
    bounds=np.tile([0.0, 1.0], (dim, 1)),
    dimensionality=dim,
)

sample_domain = f3dasm.make_nd_continuous_domain(
    bounds=np.tile([0.1, 0.4], (dim, 1)),
    dimensionality=dim,
)

sampler = f3dasm.sampling.SobolSequence(design=sample_domain, seed=seed)
samples = sampler.get_samples(numsamples=numsamples)
samples.add_output(fun(samples))


def unit_map(x):
    return np.tanh(x)


acquisition = mfb.machinelearning.acquisition_functions.ImprovementInterpolation
acquisition_hyperparameters = mfb.optimization.acquisition_optimizer.Acquisition_Parameters(
    best_f=np.inf,
    beta=4.,
    unit_map=unit_map,
    maximize=False,
)

opt_parameters = mfb.optimization.BayesianOptimizationTorch_Parameters(
    regressor=mfb.machinelearning.Sogpr,
    acquisition=acquisition,
    regressor_hyperparameters=reg_parameters,
    visualize_iteration=True,
    acquisition_hyperparameters=acquisition_hyperparameters,
    hyperparameter_selection="fixed",
)

optimizer = mfb.optimization.BayesianOptimizationTorch(
    data=ExperimentData(design=domain),
    hyperparameters=opt_parameters.__dict__,
)

optimizer.parameter.regressor_hyperparameters = reg_parameters

optimizer.parameter.visualize_gp = False

res = mfb.run_optimization_with_doe(
    optimizer=optimizer,
    function=fun,
    iterations=iterations,
    samples=samples,
)

print(res)

# plot_x = np.linspace(fun.input_domain[0, 0], fun.input_domain[0, 1], 500)[:, None]
# plt.plot(plot_x, fun(plot_x))
# plt.scatter(res.data['input'], res.data['output'])

plt.show()
