import mfb
import f3dasm
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix
import pandas as pd

domain = f3dasm.make_nd_continuous_domain(
    bounds=np.array([[0., 1.,], [0., 1.,]]),
    dimensionality=2,
)

k = 2
n = 4
N = 2 ** n

for ni in range(1, n):

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    for seed in range(k):
        sampler = mfb.sampling.SobolSequence_torch(design=domain, seed=seed,)
        samples = sampler.get_samples(numsamples=N)
        samples_input = samples.get_input_data()

        x = samples_input.x0
        y = samples_input.x1

        ax.scatter(x, y)

        for i, txt in enumerate(range(N)):
            ax.annotate(txt, (x[i], y[i]))

    for xi in range(1, 2 ** ni):
        ax.axvline(xi / 2 ** ni, color='k', linestyle='--', alpha=.25)
    for yi in range(1, 2 ** (n - ni)):
        ax.axhline(yi / 2 ** (n - ni), color='k', linestyle='--', alpha=.25)

    ax.set_xlim([0., 1.])
    ax.set_ylim([0., 1.])
    ax.set_aspect('equal', adjustable='box')

    fig.tight_layout()

plt.show()
