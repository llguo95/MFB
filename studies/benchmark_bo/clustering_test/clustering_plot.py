from matplotlib import cm, pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, ConvexHull, voronoi_plot_2d, distance_matrix
from scipy.stats import skew


# def voronoi_volumes(points):
#     v = Voronoi(points)
#     # voronoi_plot_2d(v)
#     vol = np.zeros(v.npoints)
#     for i, reg_num in enumerate(v.point_region):
#         indices = v.regions[reg_num]
#         if -1 in indices:
#             vol[i] = np.inf
#         else:
#             hull_vertices = v.vertices[indices]
#             if not ((hull_vertices >= 0.).all() and (hull_vertices <= 1.).all()):
#                 vol[i] = np.inf
#             else:
#                 hull = ConvexHull(hull_vertices)
#                 vol[i] = hull.volume

#     # skew_value = skew(vol[vol != np.inf])
#     # plt.title(str(skew_value))
#     # plt.tight_layout()
#     return vol


for i in range(1, 2):
    history_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/clustering_test/history_%d_5d.csv" % i
    df = pd.read_csv(history_path, header=[0, 1], index_col=0)

    if i == 0:
        n_init = 8
    else:
        n_init = 256

    iterations_list = np.arange(15, 150)
    skew_list = []
    # plt.figure()
    exploit_count = 0
    explore_count = 0
    for iterations in iterations_list:

        input_values = df.input.values[n_init:n_init + iterations]

        dist_mat = distance_matrix(input_values, input_values)
        dist_mat_old = dist_mat[:-1, :-1]

        dist_min_list_old = []
        for dist_row in dist_mat_old:
            # plt.hist(dist_row, alpha=.05, bins=40, color='k')
            dist_row_min = dist_row[dist_row > 0.].min()
            dist_min_list_old.append(dist_row_min)

        # old_min_median = np.amin(dist_min_list_old)
        old_min_median = np.quantile(dist_min_list_old, q=.2)
        new_min = dist_mat[-1][dist_mat[-1] > 0.].min()

        print()
        print(new_min)
        # print(np.median(np.sort(dist_mat[-1][dist_mat[-1] > 0.])[:3]))
        # print(np.var(np.sort(dist_mat[-1][dist_mat[-1] > 0.])[:3]))

        # print()
        # print('iteration %d' % iterations)
        if new_min < old_min_median:
            # print(new_min, old_min_median)
            # print('%d exploitation' % iterations)
            exploit_count += 1
        else:
            # print(new_min, old_min_median)
            # print('%d exploration' % iterations)
            explore_count += 1
        pass
    # print()
    # print('exploit count: %d' % exploit_count)
    # print('explore count: %d' % explore_count)
    # plt.hist(dist_min_list, bins=30, alpha=.5)
    # plt.title(str(skew(dist_min_list)))
    # plt.title(str(np.median(dist_min_list)))
    # dist_arr = dist_mat[np.triu_indices(len(dist_mat) - 1, 1)]

    # vols = voronoi_volumes(input_values)
    # plt.figure()
    # plt.hist(vols[vols != np.inf], bins=50)
    # skew_value = skew(vols[vols != np.inf])
    # skew_list.append(skew_value)
    # plt.title(str(skew_value))
    # plt.tight_layout()

    # output_values = df.output.values[n_init:n_init + iterations]
    # colors = cm.viridis(np.linspace(0, 1, len(input_values)))

    # plt.figure()
    # for x, y, c in zip(input_values[:, 0], input_values[:, 1], colors):
    #     plt.scatter(x, y, color=c)
    # plt.scatter(df.input.values[:n_init, 0],
    #             df.input.values[:n_init, 1], alpha=.25)
    # plt.tight_layout()

    # plt.figure()
    # plt.plot(np.minimum.accumulate(df.output.values[n_init:]))

    # plt.figure()
    # plt.plot(iterations_list, skew_list, '-o')

plt.show()
