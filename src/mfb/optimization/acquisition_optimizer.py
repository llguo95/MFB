"""Acquisition function parameter class and optimization
"""

#                                                                       Modules
# =============================================================================

# Standard
from dataclasses import dataclass
import logging
import time
from typing import Any

# Third-party
import scipy
import numpy as np
import torch

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


@dataclass
class Acquisition_Parameters():
    """Hyperparameters for Acquisition function"""

    best_f: Any = np.inf
    beta: float = 0.4
    stagnation: float = 0.
    penalty: float = 1.
    unit_map: Any = lambda x: np.tanh(x)
    maximize: bool = False
    mean_weight: float = .5
    std_weight: float = .5
    acq_weight: float = .5
    log: bool = True
    optimizer_type: str = 'LBFGS'
    acq_restarts: int = 1
    verbose_acquisition: bool = False
    fidelity_terms: str = 'CR_corr'


def optimize_acquisition(
        acq_f,
        function,
        dimensionality=None,
        optimizer_type='LBFGS',
        acq_restarts=1,
        acq_opt_iterations=100,
        jobnumber=0,
        outer_iteration=0,
        outer_iterations=0,
        fidelity=1,
        verbose_acquisition=False,
):
    """Method to optimize an acquisition function over a given domain.

    Args:
        acq_f (_type_): acquisition function to be optimized
        function (_type_): objective function to evaluate candidate
            design parameter at
        dimensionality (int): domain dimensionality

    Returns:
        new_x:
        new_obj:
        acq_val:
    """

    if dimensionality is None:
        dimensionality = function.dimensionality

    # Number of optimization trials (restarts)
    n_trial = acq_restarts

    # Initialize trial values
    x0s = torch.rand(n_trial, dimensionality)
    acq_val = -torch.inf
    new_x = None

    for i, x0 in enumerate(x0s):
        # print(i)
        x0.requires_grad_()

        # Define the optimizer
        optimizer_class = getattr(torch.optim, optimizer_type)
        optimizer = optimizer_class(params=[x0], lr=.01)

        # For each trial, initialize cap values
        # x0_max = None
        # loss_max = -torch.inf

        def closure():
            optimizer.zero_grad()
            loss = -acq_f(x0)[0]  # maximizing <=> minimizing the negative
            # if loss.isnan().item():
            #     raise Exception('loss is nan')
            # loss = -acq_f.forward(x0[None, :])[0]
            loss.backward()
            return loss

        for acq_opt_i in range(acq_opt_iterations):
            # Take a step defined within the closure
            optimizer.step(closure=closure)
            if x0.isnan().any().item():
                logging.error(
                    "job %d iteration %d / %d acq. opt. attempt %d iteration %d / %d: fid. = %d, invalid candidate values. Abandoning acquisition(s) attempt." % (
                        jobnumber, outer_iteration + 1, outer_iterations, i + 1, acq_opt_i + 1, acq_opt_iterations, fidelity,)
                )
                break

            with torch.no_grad():
                # Clamp between (scaled) design boundaries (unit cube) first
                x0[:] = x0.clamp(0, 1)

            # Record the correct (non-negated) acquisition value for maximization
            loss = acq_f(x0)[0]

            # if not loss.abs() < torch.inf:
            #     loss

            if loss > acq_val:
                # For each step, record the incumbent if any
                acq_val = loss.clone()
                new_x = x0.clone()
                # print(x0_max.tolist(), loss_max.item())
                if verbose_acquisition:
                    logging.info(
                        "job %d iteration %d / %d acq. opt. attempt %d iteration %d / %d: fid. = %d, acq. val = %f, x = %s" % (
                            jobnumber, outer_iteration + 1, outer_iterations, i + 1, acq_opt_i + 1, acq_opt_iterations, fidelity, loss.item(), x0.tolist())
                    )

        # if acq_val == -torch.inf:
        #     logging.error(
        #         "job %d iteration %d / %d acq. opt. attempt %d Failed to optimize acquisition function." % (
        #             jobnumber, outer_iteration + 1, outer_iterations, i + 1)
        #     )

        # if loss_max > acq_val:
        #     # For each trial, record the incumbent if any
        #     acq_val = loss_max.clone()
        #     new_x = x0_max.clone()

    # Return the best value found across all trials and iterations
    if new_x is None:
        logging.error(
            "job %d iteration %d / %d All acq. opt. attempts failed. Selecting random design candidate." % (jobnumber, outer_iteration + 1, outer_iterations))
        new_x = np.random.rand(1, dimensionality)
        acq_val = -np.inf
    else:
        new_x = new_x.detach().numpy()[None, :]
        acq_val = acq_val.detach().numpy().item()

    return new_x, acq_val


def optimize_multifidelity_acquisition(
        multifidelity_acq_f,
        multifidelity_function,
        dimensionality,
        optimizer_type,
        acq_restarts=1,
        acq_opt_iterations=100,
        jobnumber=0,
        outer_iteration=0,
        outer_iterations=0,
        verbose_acquisition=False,
        fidelity_selection_control=False,
        fidelity_selection_adaptive=False,
        fidelity_selection_p=None,
):
    """Method to optimize a multi-fidelity acquisition function per fidelity.

    Args:
        multifidelity_acq_f (_type_): multi-fidelity acquisition function
            to optimize
        multifidelity_function (_type_): multi-fidelity objective function to
            evaluate candidate design parameter at
        dimensionality (int): domain dimensionality

    Returns:
        new_x_tot: recommended input
        new_obj_tot: recommended output
        cost_tot: cost of recommendation
        fid_tot: recommended fidelity
    """

    new_x_fids = []
    acq_val_fids = []
    for fid, cost in enumerate(multifidelity_function.costs):

        # Define acquisition function at the selected fidelity
        def acq_f(x):
            return multifidelity_acq_f(x[None, :], fid=fid)

        # Optimize the selected acquisition function
        new_x, acq_val = optimize_acquisition(
            acq_f=acq_f,
            function=multifidelity_function.fidelity_functions[fid],
            dimensionality=dimensionality,
            optimizer_type=optimizer_type,
            acq_restarts=acq_restarts,
            acq_opt_iterations=acq_opt_iterations,
            jobnumber=jobnumber,
            outer_iteration=outer_iteration,
            outer_iterations=outer_iterations,
            fidelity=fid,
            verbose_acquisition=verbose_acquisition,
        )

        # Collect candidate inputs and corresponding acquisition values
        new_x_fids.append(new_x)
        acq_val_fids.append(acq_val)

    # Determine which fidelity to evaluate from
    if fidelity_selection_control:
        if not fidelity_selection_adaptive:
            fidelity_selection_p = (1 / np.array(multifidelity_function.costs)) / \
                np.sum(1 / np.array(multifidelity_function.costs))
        new_fid = int(np.random.choice([0, 1], 1, p=fidelity_selection_p))
    else:
        new_fid = np.argmax(acq_val_fids)

    # Determine the new cost and candidate input
    # new_cost = multifidelity_function.costs[new_fid]
    new_x = new_x_fids[new_fid]

    # return new_x, new_cost, new_fid
    return new_x, new_fid
