import numpy as np
from matplotlib import pyplot as plt

import f3dasm
from f3dasm.design import ExperimentData

import mfb

import gpytorch

### reg parameters

dim = 1
seed = 123
noisy_data_bool = 0
numsamples = 100
fun_class = f3dasm.datageneration.functions.Sphere
training_iter = 50
kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel()) \
     #+ gpytorch.kernels.ScaleKernel(gpytorch.kernels.CosineKernel())
# plot_mll = 1
# plot_gpr = 1
# train_surrogate = True
n_test = 500

reg_parameters = mfb.machinelearning.gpr.Sogpr_Parameters(
    likelihood=gpytorch.likelihoods.GaussianLikelihood(),
    kernel=kernel,
    noise_fix=1 - noisy_data_bool,
    training_iter=training_iter,
    verbose_training=0,
)

###

### opt parameters

iterations = 10
number_of_samples = 15

###

fun = fun_class(
    dimensionality=dim,
    scale_bounds=np.tile([0.0, 1.0], (dim, 1)),
    offset=False,
    )

parameter_DesignSpace = f3dasm.make_nd_continuous_domain(
    bounds=np.tile([0.0, 1.0], (dim, 1)),
    dimensionality=dim,
)

sampler = f3dasm.sampling.SobolSequence(design=parameter_DesignSpace, seed=seed)

optimizer = mfb.optimization.BayesianOptimizationTorch(
    data=ExperimentData(design=parameter_DesignSpace),
    )
    
# optimizer.init_parameters()
optimizer.parameter.n_init = number_of_samples
optimizer.parameter.regressor_hyperparameters = reg_parameters
# optimizer.parameter.regressor_hyperparameters.noise_fix = True
# optimizer.parameter.kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.CosineKernel())
# optimizer.parameter.acquisition = mfb.machinelearning.acquisition_functions.ProbabilityOfImprovement
optimizer.parameter.acquisition = mfb.machinelearning.acquisition_functions.ExpectedImprovement
optimizer.parameter.acquisition_hyperparameters = mfb.optimization.bayesianoptimization_torch.Acquisition_Parameters(
    best_f=-np.inf,
    maximize=False,
)
optimizer.parameter.visualize_gp = False

res = f3dasm.run_optimization(
    optimizer=optimizer,
    function=fun,
    sampler=sampler,
    iterations=iterations,
    seed=seed,
    number_of_samples=number_of_samples,
)

res.data['output'] = optimizer.scaler.inverse_transform(res.data['output'])

print(res.data)

# plot_x = np.linspace(fun.input_domain[0, 0], fun.input_domain[0, 1], 500)[:, None]
# plt.plot(plot_x, fun(plot_x))
# plt.scatter(res.data['input'], res.data['output'])

plt.show()