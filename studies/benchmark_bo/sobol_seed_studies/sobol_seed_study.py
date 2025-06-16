import mfb
import f3dasm
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix
import pandas as pd

domain = f3dasm.make_nd_continuous_domain(
    bounds=np.array([[0., 1.,], [0., 1.,]]),
    # bounds=np.array([[0.6, 1.,], [0., 0.6,]]),
    dimensionality=2,
)

k = 1
n = 16

fig, ax = plt.subplots(1, 1, figsize=(6, 5))
fig2, ax2 = plt.subplots(1, 1)

samples_input_list = []
for seed in range(k):
    sampler = mfb.sampling.SobolSequence_torch(design=domain, seed=seed,)
    samples = sampler.get_samples(numsamples=n)
    samples_input = samples.get_input_data()

    x = samples_input.x0
    y = samples_input.x1

    ax.plot(x, y, 'r.')
    samples_input_list.append(samples_input)

samples_input = pd.concat(samples_input_list)
dist_mat = distance_matrix(samples_input, samples_input)
dist_min_list = []
for dist_row in dist_mat:
    dist_row_min = dist_row[dist_row > 0.].min()
    dist_min_list.append(dist_row_min)
ax2.hist(dist_min_list, color='r', bins=50, ec='k')
dist_median = np.median(dist_min_list)
print(dist_median)

sampler = mfb.sampling.SobolSequence_torch(design=domain, seed=0,)
samples = sampler.get_samples(numsamples=k * n)
samples_input = samples.get_input_data()

x = samples_input.x0
y = samples_input.x1

dist_mat = distance_matrix(samples_input, samples_input)
dist_min_list = []
for dist_row in dist_mat:
    dist_row_min = dist_row[dist_row > 0.].min()
    dist_min_list.append(dist_row_min)

ax2.hist(dist_min_list, color='b', bins=50, ec='k')
dist_median = np.median(dist_min_list)
print(dist_median)

ax.plot(x, y, 'b.')

ax.set_xlim([0., 1.])
ax.set_ylim([0., 1.])
ax.set_aspect('equal', adjustable='box')

fig.tight_layout()
fig2.tight_layout()

plt.show()
