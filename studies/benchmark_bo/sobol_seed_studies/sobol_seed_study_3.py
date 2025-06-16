import mfb
import f3dasm
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix

np.random.seed(seed=0)

numsamples_pow = 6
numsamples_multiplicity = 2

domain = f3dasm.make_nd_continuous_domain(
    bounds=np.array([[0., 1.,]] * 2),
    # bounds=np.array([[0.6, 1.,], [0., 0.6,]]),
    dimensionality=2,
)

sampler = mfb.sampling.SobolSequence_torch(
    design=domain, seed=0,)
samples = sampler.get_samples(
    numsamples=2 ** numsamples_pow * numsamples_multiplicity)
samples_input = samples.get_input_data()

x = samples_input.x0.values
y = samples_input.x1.values

xs = []
ys = []
for m in range(numsamples_multiplicity):
    indices = np.arange(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow)
    # if m > 0:
    #     indices = np.arange(m * 2 ** numsamples_pow + 1,
    #                         (m + 1) * 2 ** numsamples_pow)
    # indices = np.random.permutation(
    #     range(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow))
    # if m > 0:
    #     indices = np.random.permutation(
    #         range(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow))
    # else:
    #     indices = range(m * 2 ** numsamples_pow, (m + 1) * 2 ** numsamples_pow)
    xs.append(x[indices])
    ys.append(y[indices])

discrepancy_list = []
for a in np.random.rand(500, 2):
    discrepancy = np.abs(
        np.sum(np.sum(samples_input.values <= a, axis=1) == 2) /
        len(samples_input) - np.prod(a)
    )
    discrepancy_list.append(discrepancy)
print('Star-discrepancy estimate: %f' % np.amax(discrepancy_list))

dist_mat = distance_matrix(samples_input.values, samples_input.values)
dist_min_list = []
for dist_row in dist_mat:
    dist_row_min = dist_row[dist_row > 0.].min()
    dist_min_list.append(dist_row_min)
dist_median = np.median(dist_min_list)
print('Average minimum distance: %f' % dist_median)

print('Average x-distance between SSA samples: %f' %
      np.mean(np.abs(xs[1] - xs[0])))
print('Variance x-distance between SSA samples: %f' %
      np.var(np.abs(xs[1] - xs[0])))
print('Average y-distance between SSA samples: %f' %
      np.mean(np.abs(ys[1] - ys[0])))
print('Variance y-distance between SSA samples: %f' %
      np.var(np.abs(ys[1] - ys[0])))

n_min = numsamples_pow // 2 - 2 + numsamples_pow % 2
n_max = numsamples_pow // 2 + 2
for k in range(n_min, n_max + 1):
    # for k in range(numsamples_pow + 1):
    fig, ax = plt.subplots(1, 1, figsize=(6, 5.5))

    for j, (x, y) in enumerate(zip(xs, ys)):
        color = ['red', 'blue', 'green', 'orange', 'purple'][j]
        for i, (x_el, y_el) in enumerate(zip(x, y)):
            ax.scatter(x_el, y_el, c=color)
            if i % 2 == 0:
                ax.annotate(i, (x_el, y_el), color=color)

    for xl in np.linspace(0, 1, 2 ** k + 1)[:-1]:
        ax.axvline(x=xl, color='k', linestyle='--', alpha=.25)
    for yl in np.linspace(0, 1, 2 ** (numsamples_pow - k) + 1)[1:]:
        ax.axhline(y=yl, color='k', linestyle='--', alpha=.25)

    ax.set_xlim([0., 1.])
    ax.set_ylim([0., 1.])
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()

plt.show()
