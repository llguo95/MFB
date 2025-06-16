import f3dasm
from matplotlib import pyplot as plt
import mfb
import numpy as np
from scipy.spatial import Voronoi, ConvexHull, voronoi_plot_2d
from scipy.stats import skew


def voronoi_volumes(points):
    v = Voronoi(points)
    # voronoi_plot_2d(v)
    # plt.tight_layout()
    vol = np.zeros(v.npoints)
    for i, reg_num in enumerate(v.point_region):
        indices = v.regions[reg_num]
        if -1 in indices:
            vol[i] = np.inf
        else:
            hull_vertices = v.vertices[indices]
            if not ((hull_vertices >= 0.).all() and (hull_vertices <= 1.).all()):
                vol[i] = np.inf
            else:
                hull = ConvexHull(hull_vertices)
                vol[i] = hull.volume
    return vol


bounds = np.array([[0., 1.,], [0., 1.]])
domain = f3dasm.make_nd_continuous_domain(bounds=bounds, dimensionality=2)
sampler = mfb.sampling.SobolSequence_torch(design=domain, seed=0)

numsamples_list = [500]  # np.arange(100, 1000, 100)
skew_list = []
for numsamples in numsamples_list:
    samples = sampler.get_samples(numsamples=numsamples)
    input_values = samples.get_input_data().values
    vol = voronoi_volumes(input_values)
    skew_list.append(skew(vol[vol != np.inf]))

    plt.figure()
    plt.hist(vol[vol != np.inf], bins=40)
    plt.tight_layout()

plt.figure()
plt.plot(numsamples_list, skew_list, '-o')

plt.show()
