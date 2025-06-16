from scipy.stats.qmc import LatinHypercube, Sobol
import matplotlib.pyplot as plt

for sampler_class in [LatinHypercube, Sobol]:
    sampler = sampler_class(d=2)
    samples = sampler.random(n=128)
    print(samples)

    fig, ax = plt.subplots(1, 1)
    ax.scatter(samples[:, 0], samples[:, 1])
    ax.set_aspect('equal')
    fig.tight_layout()

plt.show()
