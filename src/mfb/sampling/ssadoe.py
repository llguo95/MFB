#                                                                       Modules
# =============================================================================

# Third-party
from SALib.util import compute_groups_matrix
import f3dasm
from matplotlib import pyplot as plt
from mfb.sampling.sobolsequence_torch import SobolSequence_torch
import numpy as np
import warnings

#                                                          Authorship & Credits
# =============================================================================
__author__ = 'Leo Guo (L.L.Guo@tudelft.nl)'
__credits__ = ['Leo Guo', 'SALib authors']
__status__ = 'Alpha'
# =============================================================================
#
# =============================================================================


def plot_S1_convergence(dim, X_list, Y_list, axs, axs_conv, sp, order=1, alpha=1., offsets=None, form=None, calc_second_order=False):
    r"""Function to visualize the convergence of the first order variance-based
        sensitivity index (S1) as a function of the no. of used designs.
    Args:
        X: Saltelli-Sobol' sensitivity analysis design inputs
        Y: Saltelli-Sobol' sensitivity analysis design outputs
        sp: SALib.ProblemSpec container for index calculation
    """

    np.random.seed(seed=123)

    if calc_second_order:
        group_size = 2 * dim + 2
    else:
        group_size = dim + 2

    if offsets is None:
        ylims = [[-0.5, 1.5]] * dim
    else:
        ylims = [[offset - .25, offset + .25] for offset in offsets]

    s_order_list_trials = []

    for data_seed in range(len(X_list)):
        X = X_list[data_seed]
        Y = Y_list[data_seed]

        s_order_list = []
        n_range = []
        for i in range(1, (len(X) - len(X) % group_size) // group_size):

            if i % 50 != 0:
                continue

            n_range.append(i * group_size)

            indices = np.arange(i * group_size)
            sp.set_samples(X[np.hstack(indices)])
            sp.set_results(Y[np.hstack(indices)])

            sp.analyze_sobol(calc_second_order=calc_second_order)
            if len(s_order_list) == 0:
                if order == 2:
                    new_s_order = np.array([sp.analysis['S%s' % order][i, j]
                                            for i in range(dim) for j in range(dim) if i < j])
                else:
                    new_s_order = sp.analysis['S%s' % order]
            else:
                if order == 2:
                    new_s_order = alpha * \
                        np.array([sp.analysis['S%s' % order][i, j]
                                  for i in range(dim) for j in range(dim) if i < j]) + \
                        (1 - alpha) * s_order_list[-1]
                else:
                    new_s_order = alpha * \
                        sp.analysis['S%s' % order] + \
                        (1 - alpha) * s_order_list[-1]

            # if order == 2:
            #     print(new_s_order)

            s_order_list.append(new_s_order)

        s_order_list_trials.append(s_order_list)

    print(sp)

    qs = [0., .25, .5, .75, 1.]

    _, q1, median, q3, _ = [np.quantile(
        s_order_list_trials, q=q, axis=0) for q in qs]

    upper_whisker = q3 + 1.5 * (q3 - q1)
    lower_whisker = q1 - 1.5 * (q3 - q1)

    if axs is not None:
        for j in range(dim):
            axs[j].plot(
                n_range, median[:, j], color='b', label='median',
            )
            axs[j].fill_between(
                n_range, q1[:, j], q3[:, j], alpha=.25, color='b', label='IQR'
            )
            axs[j].fill_between(
                n_range, lower_whisker[:, j], upper_whisker[:, j], alpha=.1, color='b', label='1.5 x IQR'
            )
            if offsets is not None:
                axs[j].axhline(offsets[j], color='r', linestyle='--')
            axs[j].set_ylim(ylims[j])
            axs[j].set_title(sp['names'][j])
            axs[j].set_ylabel('S1')
            axs[j].grid()

    if axs_conv is not None:
        absolute_errors = np.abs(s_order_list_trials - offsets)
        q0_e, q1_e, median_e, q3_e, q4_e = [np.quantile(
            np.sum(absolute_errors, axis=2), q=q, axis=0) for q in qs]

        p = axs_conv.semilogy(
            n_range, median_e, '-o', label=form,
        )
        color = p[0].get_color()
        axs_conv.fill_between(
            n_range, q1_e, q3_e, color=color, alpha=.25,
        )
        axs_conv.fill_between(
            n_range, q0_e, q4_e, color=color, alpha=.1,
        )

    return axs, axs_conv


def generate_qr_ssadoe(N: int, D: int, seed: int = 0, groups=False, return_sobol=False, form='wide', calc_second_order=False):
    r"""Function to build N * (D + 2) quantity of D-dimensional Saltelli-Sobol'
        variance-based analysis samples given N quantity of 2 * D-dimensional
        quasi-randomly distributed samples.
    Args:
        N: number of (quasi-random) experimental designs
        D: number of parameters in each design
        groups: (optional) list of str indicating which group each design
            variable belongs to
        seed: (optional) seed for permuting half of the Sobol' samples
        return_sobol: (optional bool) generate and return (unmixed) Sobol' samples
            of shape qr_sequence.shape
        form: (optional) design matrix construction method. 'wide' indicates
            the standard method presented in [1].
    Returns:
        qr_sequence: (2 * N, D)-shaped aggregation numpy array with
            quasi-randomly distributed samples used to construct
            saltelli_sequence
        saltelli_sequence: (N * (D + 2), D)-shaped numpy array as constructed
            in [1]

    [1] Saltelli, Andrea, et al. "Variance based sensitivity analysis of model
        output. Design and estimator for the total sensitivity index."
        Computer physics communications 181.2 (2010): 259-270.
    """

    np.random.seed(seed=0)

    if form == 'wide':
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=np.tile([0.0, 1.0], (2 * D, 1)),
            dimensionality=2 * D,
        )

        sampler = SobolSequence_torch(
            design=data_parameter_domain, seed=seed
        )
        base_sequence = sampler.sample_continuous(numsamples=N)

    elif form == 'long':
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=np.tile([0.0, 1.0], (D, 1)),
            dimensionality=D,
        )

        sampler = SobolSequence_torch(
            design=data_parameter_domain, seed=seed
        )
        base_sequence_double = sampler.sample_continuous(numsamples=2 * N)

        base_sequence = np.hstack(
            (np.random.permutation(base_sequence_double[:N]),
             np.random.permutation(base_sequence_double[N:]))
            # (base_sequence_double[:N],
            #  base_sequence_double[N:])
        )

    qr_sequence = np.vstack(
        (base_sequence[:, :D], base_sequence[:, D:])
    )

    # Constructing the Saltelli ("design mixing") sequence
    if not groups:
        Dg = D
    else:
        G, group_names = compute_groups_matrix(groups)
        Dg = len(set(group_names))

    if calc_second_order:
        saltelli_sequence = np.zeros([(2 * Dg + 2) * N, D])
    else:
        saltelli_sequence = np.zeros([(Dg + 2) * N, D])

    index = 0

    for i in range(N):
        # Copy matrix "A"
        for j in range(D):
            saltelli_sequence[index, j] = base_sequence[i, j]

        index += 1

        # Cross-sample elements of "B" into "A"
        for k in range(Dg):
            for j in range(D):
                if (not groups and j == k)\
                        or (groups and group_names[k] == groups[j]):
                    saltelli_sequence[index, j] = base_sequence[i, j + D]
                else:
                    saltelli_sequence[index, j] = base_sequence[i, j]

            index += 1

        # Cross-sample elements of "A" into "B"
        # Only needed if you're doing second-order indices
        if calc_second_order:
            for k in range(Dg):
                for j in range(D):
                    if (not groups and j == k) or (
                        groups and group_names[k] == groups[j]
                    ):
                        saltelli_sequence[index, j] = base_sequence[i, j]
                    else:
                        saltelli_sequence[index, j] = base_sequence[i, j + D]

                index += 1

        # Copy matrix "B"
        for j in range(D):
            saltelli_sequence[index, j] = base_sequence[i, j + D]

        index += 1

    if return_sobol:
        data_parameter_domain = f3dasm.make_nd_continuous_domain(
            bounds=np.tile([0.0, 1.0], (2 * D, 1)),
            dimensionality=D,
        )

        sampler = SobolSequence_torch(
            design=data_parameter_domain, seed=seed
        )

        sobol_sequence_qr = sampler.sample_continuous(numsamples=2 * N)
        sobol_sequence_ssa = sampler.sample_continuous(numsamples=N * (D + 2))

        return qr_sequence, saltelli_sequence, sobol_sequence_qr, sobol_sequence_ssa
    else:
        return qr_sequence, saltelli_sequence


def qrdoe_to_ssadoe(qrdoe, groups=False, seed=0,):
    r"""Function to build N * (D + 2) quantity of D-dimensional Saltelli-Sobol' 
        variance-based analysis samples given N quantity of 2 * D-dimensional 
        quasi-randomly distributed samples.
    Args:
        qrdoe: (N, D)-shaped numpy array
        groups: (optional) list of str indicating which group each design 
            variable belongs to
        seed: (optional) seed for permuting half of the Sobol' samples
    Returns:
        saltelli_sequence: (N * (D + 2), D)-shaped numpy array as constructed
            in [1]

    [1] Saltelli, Andrea, et al. "Variance based sensitivity analysis of model 
        output. Design and estimator for the total sensitivity index." 
        Computer physics communications 181.2 (2010): 259-270.
    """

    np.random.seed(seed=seed)

    if len(qrdoe) % 2:
        warnings.warn(
            "Length of qrdoe is not even. Truncating the final design."
        )
        qrdoe = qrdoe[:-1]

    N_base, D = qrdoe.shape

    if groups and len(groups) != D:
        warnings.warn(
            "Length of groups list is not equal to\
            design space dimensionality. Setting groups = False."
        )
        groups = False

    N = N_base // 2

    # base_sequence = np.hstack((qrdoe[:N], np.random.permutation(qrdoe[N:])))
    base_sequence = np.hstack(
        (np.random.permutation(qrdoe[:N]),
         np.random.permutation(qrdoe[N:]))
    )
    # base_sequence = np.hstack((qrdoe[:N], qrdoe[N:]))
    # base_sequence = np.hstack(
    #     (qrdoe[:N], np.vstack((qrdoe[N + 1:], qrdoe[N]))))

    if not groups:
        Dg = D
    else:
        G, group_names = compute_groups_matrix(groups)
        Dg = len(set(group_names))

    saltelli_sequence = np.zeros([(Dg + 2) * N, D])

    index = 0

    for i in range(N):
        # Copy matrix "A"
        for j in range(D):
            saltelli_sequence[index, j] = base_sequence[i, j]

        index += 1

        # Cross-sample elements of "B" into "A"
        for k in range(Dg):
            for j in range(D):
                if (not groups and j == k)\
                        or (groups and group_names[k] == groups[j]):
                    saltelli_sequence[index, j] = base_sequence[i, j + D]
                else:
                    saltelli_sequence[index, j] = base_sequence[i, j]

            index += 1

        # Copy matrix "B"
        for j in range(D):
            saltelli_sequence[index, j] = base_sequence[i, j + D]

        index += 1

    return saltelli_sequence
