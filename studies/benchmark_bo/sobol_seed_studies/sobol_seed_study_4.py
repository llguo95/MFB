import mfb
import f3dasm
from mfb.sampling.ssadoe import generate_qr_ssadoe
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix
from scipy.stats.qmc import discrepancy


np.random.seed(seed=0)


def long_construction(numsamples_pow, dimensionality=2, numsamples_multiplicity=2, permute=True,):
    domain = f3dasm.make_nd_continuous_domain(
        bounds=np.array([[0., 1.,]] * dimensionality),
        dimensionality=dimensionality,
    )

    sampler = mfb.sampling.SobolSequence_torch(
        design=domain, seed=0,)
    samples = sampler.get_samples(
        numsamples=2 ** numsamples_pow * numsamples_multiplicity)
    samples_input = samples.get_input_data()

    # x = samples_input.x0.values
    # y = samples_input.x1.values

    xs = []
    # ys = []
    for m in range(numsamples_multiplicity):
        if permute:
            indices = np.random.permutation(
                range(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow))
        else:
            indices = np.arange(m * 2 ** numsamples_pow,
                                (m + 1) * 2 ** numsamples_pow)
        # if m > 0:
        #     indices = np.arange(m * 2 ** numsamples_pow,
        #                         (m + 1) * 2 ** numsamples_pow)
        # if m > 0:
        #     indices = np.random.permutation(
        #         range(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow))
        # else:
        #     indices = range(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow)
        xs.append(samples_input.loc[indices].values)

    return xs


def wide_construction(numsamples_pow, dimensionality=2, numsamples_multiplicity=1):
    domain = f3dasm.make_nd_continuous_domain(
        bounds=np.array([[0., 1.,]] * dimensionality * 2),
        dimensionality=dimensionality * 2,
    )

    sampler = mfb.sampling.SobolSequence_torch(
        design=domain, seed=0,)
    samples = sampler.get_samples(
        numsamples=2 ** numsamples_pow * numsamples_multiplicity)
    samples_input = samples.get_input_data()

    xs = []
    xs.append(samples_input[samples_input.columns[:dimensionality]].values)
    xs.append(samples_input[samples_input.columns[dimensionality:]].values)

    return xs


def calc_star_discrepancy(dimensionality, numsamples_pow, xs):
    discrepancy_list = []
    for a in np.random.rand(500, dimensionality):
        discrepancy = np.abs(
            np.sum(np.sum(np.vstack(xs) <= a, axis=1) == dimensionality) /
            2 ** (numsamples_pow + 1) - np.prod(a)
        )
        discrepancy_list.append(discrepancy)
    star_discrepancy = np.amax(discrepancy_list)
    return star_discrepancy


def calc_median_min_dist(xs):
    dist_mat = distance_matrix(np.vstack(xs), np.vstack(xs))
    dist_min_list = []
    for dist_row in dist_mat:
        dist_row_min = dist_row[dist_row > 0.].min()
        dist_min_list.append(dist_row_min)
    dist_median = np.median(dist_min_list)
    return dist_median


fig, ax = plt.subplots(1, 1)
fig2, ax2 = plt.subplots(1, 1)
fig3, ax3 = plt.subplots(1, 1)
for dimensionality in np.arange(2, 7, 2):
    # for dimensionality in np.arange(1, 2):
    long_perm_mean_list = []
    long_perm_sdis_list = []
    long_perm_cdis_list = []
    long_perm_mmd_list = []
    long_mean_list = []
    wide_mean_list = []
    wide_sdis_list = []
    wide_cdis_list = []
    wide_mmd_list = []
    ssa_sdis_list = []
    ssa_cdis_list = []
    ssa_mmd_list = []
    numsamples_pow_range = np.arange(1, 11)
    for numsamples_pow in numsamples_pow_range:

        saltelli_sequence = generate_qr_ssadoe(
            N=2 ** numsamples_pow, D=dimensionality
        )
        ssadoe_mmd = calc_median_min_dist(
            xs=saltelli_sequence) / np.sqrt(dimensionality)
        ssadoe_sdis = calc_star_discrepancy(numsamples_pow=numsamples_pow,
                                            dimensionality=dimensionality, xs=saltelli_sequence)
        ssadoe_cdis = discrepancy(sample=np.vstack(saltelli_sequence))
        ssa_mmd_list.append(ssadoe_mmd)
        ssa_sdis_list.append(ssadoe_sdis)
        ssa_cdis_list.append(ssadoe_cdis)

        xs = long_construction(
            numsamples_pow=numsamples_pow, dimensionality=dimensionality, numsamples_multiplicity=2, permute=False)
        long_mean_list.append(
            np.abs(np.mean(np.abs(xs[1] - xs[0]), axis=0) - 1 / 3))

        xs = long_construction(
            numsamples_pow=numsamples_pow, dimensionality=dimensionality, numsamples_multiplicity=2,)
        dist_median = calc_median_min_dist(xs) / np.sqrt(dimensionality)
        star_discrepancy = calc_star_discrepancy(
            dimensionality, numsamples_pow, xs)
        central_discrepancy = discrepancy(sample=np.vstack(xs), method='MD')

        long_perm_mean_list.append(
            np.abs(np.mean(np.abs(xs[1] - xs[0]), axis=0) - 1 / 3))
        long_perm_mmd_list.append(dist_median)
        long_perm_sdis_list.append(star_discrepancy)
        long_perm_cdis_list.append(central_discrepancy)

        xs = wide_construction(
            numsamples_pow=numsamples_pow, dimensionality=dimensionality, numsamples_multiplicity=1)
        dist_median = calc_median_min_dist(xs) / np.sqrt(dimensionality)
        star_discrepancy = calc_star_discrepancy(
            dimensionality, numsamples_pow, xs)
        central_discrepancy = discrepancy(sample=np.vstack(xs), method='MD')

        wide_mean_list.append(
            np.abs(np.mean(np.abs(xs[1] - xs[0]), axis=0) - 1 / 3))
        wide_mmd_list.append(dist_median)
        wide_sdis_list.append(star_discrepancy)
        wide_cdis_list.append(central_discrepancy)

    p = ax.plot(2 ** numsamples_pow_range,
                3 * np.mean(long_mean_list, axis=1), 'o', linestyle='solid', label='long %dD' % dimensionality)
    color = p[0].get_color()
    ax.plot(2 ** numsamples_pow_range,
            3 * np.mean(long_perm_mean_list, axis=1), 'o', color=color, linestyle='dashed', label='long perm %dD' % dimensionality)
    ax2.plot(2 * 2 ** numsamples_pow_range, long_perm_cdis_list, 'o', color=color,
             linestyle='solid', label='long %dD' % dimensionality)
    ax3.plot(2 * 2 ** numsamples_pow_range, long_perm_mmd_list, 'o', color=color,
             linestyle='solid', label='long %dD' % dimensionality)
    ax.plot(2 ** numsamples_pow_range,
            3 * np.mean(wide_mean_list, axis=1), 'o', color=color, linestyle='dotted', label='wide %dD' % dimensionality)
    ax2.plot(2 * 2 ** numsamples_pow_range, wide_cdis_list, 'o', color=color,
             linestyle='dotted', label='wide %dD' % dimensionality)
    ax3.plot(2 * 2 ** numsamples_pow_range, wide_mmd_list, 'o', color=color,
             linestyle='dotted', label='wide %dD' % dimensionality)
    ax2.plot(2 ** numsamples_pow_range * (dimensionality + 2), ssa_cdis_list, 'o', color=color,
             linestyle='dashed', label='ssa %dD' % dimensionality)
    ax3.plot(2 ** numsamples_pow_range * (dimensionality + 2), ssa_mmd_list, 'o', color=color,
             linestyle='dashed', label='ssa %dD' % dimensionality)

ax.set_xscale('log')
ax2.set_xscale('log')
ax3.set_xscale('log')
ax.set_yscale('log')
ax2.set_yscale('log')
ax3.set_yscale('log')
ax.set_xlabel('$N$')
ax2.set_xlabel('No. of designs')
ax3.set_xlabel('No. of designs')
ax.set_ylabel('Relative error')
ax2.set_ylabel('Mixture discrepancy')
ax3.set_ylabel('Median minimum distance / $\sqrt{D}$')
ax.legend()
ax2.legend()
ax3.legend()
ax.grid()
ax2.grid()
ax3.grid()
fig.tight_layout()
fig2.tight_layout()
fig3.tight_layout()

# fig.savefig(
#     "/home/leoguo/GitHub/MFB/studies/benchmark_bo/sobol_seed_studies/img/AB_averages.svg"
# )
# fig2.savefig(
#     "/home/leoguo/GitHub/MFB/studies/benchmark_bo/sobol_seed_studies/img/AB_mdis.svg"
# )
# fig3.savefig(
#     "/home/leoguo/GitHub/MFB/studies/benchmark_bo/sobol_seed_studies/img/AB_mmd.svg"
# )

# plt.close(fig)
plt.show()
