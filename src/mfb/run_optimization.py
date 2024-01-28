"""
Module to optimize benchmark optimization functions
"""
#                                                                       Modules
# =============================================================================

# Standard
from typing import List

# Third-party
import numpy as np
import f3dasm

# Locals
from .functions import MultiFidelityFunction

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'Martin van der Schelling']
__status__ = 'Stable'
# =============================================================================
#
# =============================================================================


def run_initial_doe(
        number_of_samples: int or List[int],
        sampler: f3dasm.Sampler,
        function: f3dasm.Function,
):
    # Method needed?
    """Method to construct & save initial DoE *sequentially*.
    Not recommended when parallelization options are available.

    Args:
        number_of_samples (int or List[int]): number of sample outputs
            to evaluate
        sampler (f3dasm.Sampler): sampler used to sample the design domain
        function (f3dasm.Function): function to evaluate outputs of

    Returns:
        ...
    """

    multifidelity_samples_list = []

    # Get samples for initial DoE
    for i, fidelity_function_i in enumerate(function.fidelity_functions):

        samples = sampler[i].get_samples(numsamples=number_of_samples[i])

        samples.add_output(output=fidelity_function_i(samples))

        samples.data.data[('input', 'fidelity')] = i * \
            np.ones(len(samples.data))
        samples.data.data = samples.data.data.sort_index(axis=1)

        multifidelity_samples_list.append(samples)

    return multifidelity_samples_list


def run_optimization_with_doe(
    optimizer: f3dasm.optimization.Optimizer,
    function: f3dasm.Function,
    iterations: int,
    samples: f3dasm.design.ExperimentData,
    budget: int = None,
    jobnumber: int = 0,
) -> f3dasm.design.ExperimentData:
    """Run optimization on some benchmark function

    Parameters
    ----------
    optimizer
        the optimizer used
    function
        the function to be optimized
    iterations
        number of iterations
    samples
        samples provided as initial DoE for optimizer

    Returns
    -------
        Data object with the optimization data results
    """

    optimizer.set_data(samples)

    # Iterate
    if budget is None:
        optimizer.iterate(iterations=iterations,
                          function=function, jobnumber=jobnumber)
        res_data = optimizer.extract_data()

        if optimizer.parameter.acquisition_hyperparameters.maximize:
            rec = res_data.data.data.iloc[res_data.data.data.output.idxmax()]
        else:
            rec = res_data.data.data.iloc[res_data.data.data.output.idxmin()]
        x_rec = rec.input.values

        # Unscale candidate design
        lower, upper = function.scale_bounds.T
        x_rec_unscaled = x_rec * (upper - lower) + lower

        y_rec = rec.output.values.flatten()

        res = {
            "history": res_data.data.data,
            "x_rec": x_rec_unscaled,
            'y_rec': y_rec,
        }

    else:
        optimizer.multifidelity_function = function
        # multifidelity_samples_list = []

        # # Format samples for initial DoE
        # for i in range(2):

        #     samples[i].data.data[('input', 'fidelity')] = i * \
        #         np.ones(len(samples[i].data))
        #     samples[i].data.data = samples[i].data.data.sort_index(axis=1)

        #     multifidelity_samples_list.append(samples[i])

        # optimizer.set_data(multifidelity_samples_list)

        optimizer.iterate(iterations=iterations,
                          multifidelity_function=function, budget=budget, jobnumber=jobnumber)

        res = optimizer.extract_data()

    # res['history'].to_csv('history_%d.csv' % jobnumber)

    # Reset the parameters
    optimizer.__post_init__()

    return res


def run_multi_fidelity_optimization(
    optimizer: f3dasm.optimization.Optimizer,
    function: MultiFidelityFunction,
    sampler: List[f3dasm.sampling.Sampler],
    iterations: int,
    seed: int,
    number_of_samples: List[int],
    budget: int,
) -> f3dasm.design.ExperimentData:
    """Run optimization of a multi-fidelity function
    """

    for sampler_fid in sampler:
        sampler_fid.set_seed(seed)

    multifidelity_samples_list = []

    # Get samples for initial DoE
    for i, fidelity_function_i in enumerate(function.fidelity_functions):

        samples = sampler[i].get_samples(numsamples=number_of_samples[i])

        samples.add_output(output=fidelity_function_i(samples))

        samples.data.data[('input', 'fidelity')] = i * \
            np.ones(len(samples.data))
        samples.data.data = samples.data.data.sort_index(axis=1)

        multifidelity_samples_list.append(samples)

    optimizer.set_data(multifidelity_samples_list)

    # Iterate
    optimizer.iterate(iterations=iterations,
                      multifidelity_function=function, budget=budget)
    res = optimizer.extract_data()

    # Reset the parameters
    optimizer.__post_init__()

    return res
