import SALib
from matplotlib import pyplot as plt
import mfb
import numpy as np

N = 512
D = 1
data_fun_name = 'SobolGstar'
order = 2
calc_second_order = True

data_fun_class = mfb.functions.find_function(data_fun_name)
data_bounds = np.tile([0.0, 1.0], (D, 1))

data_fun = data_fun_class(
    dimensionality=D,
    scale_bounds=data_bounds,
    offset=False,
    seed=0,
)

x_min, y_min = data_fun.get_global_minimum(d=D)


if data_fun_name in ['Sphere']:
    offsets = np.array([1 / D] * D)
elif data_fun_name in ['SobolGstar']:
    Vi = data_fun.alpha ** 2 / \
        ((1 + 2 * data_fun.alpha) * (1 + data_fun.a) ** 2)
    V = (np.prod(1 + Vi) - 1)
    if order == 1:
        offsets = Vi / V
    if order == 'T':
        offsets = Vi / V * np.prod(1 + Vi) / (1 + Vi)
    if order == 2:
        offsets = np.array([(1 + Vi[a]) * (1 + Vi[b]) - 1
                            for a in range(D) for b in range(D) if a < b]) / V
        offsets

design_indices = [0, 2]
remaining_indices = [i for i in range(D) if i not in design_indices]

XZ = np.random.rand(10 ** 4, D)
XZ2 = XZ.copy()
XZ2[:, remaining_indices] = np.random.rand(*XZ[:, remaining_indices].shape)

Y = data_fun(XZ)
Y2 = data_fun(XZ2)

S12 = (np.mean(Y * Y2) - np.mean((Y + Y2) / 2) ** 2) / \
    (np.mean((Y ** 2 + Y2 ** 2) / 2) - np.mean((Y + Y2) / 2) ** 2)


if D == 1:
    plot_grid = np.linspace(0, 1, 200)[:, None]
    plot_obj = data_fun(plot_grid)
    fig, ax = plt.subplots(nrows=1, ncols=1)
    ax.plot(plot_grid, plot_obj)
    ax.plot(x_min[0, 0], y_min.item(), 'r*')
    fig.tight_layout()

if D == 2:
    plot_grid = np.linspace(0, 1, 50)
    mesh = np.meshgrid(plot_grid, plot_grid)
    mesh_list = np.asarray(mesh).reshape(2, -1).T
    mesh_list_obj = data_fun(mesh_list)
    mesh_obj = mesh_list_obj.reshape(mesh[0].shape)

    # contour plot
    fig, ax = plt.subplots(nrows=1, ncols=1)
    c = ax.contourf(*mesh, mesh_obj, levels=50)
    ax.plot(x_min[0, 0], x_min[0, 1], 'r*')
    # ax.tripcolor(*data_ssa_input.T, data_ssa_output.flatten())
    fig.colorbar(c)
    fig.tight_layout()

    # surface plot
    fig2, ax2 = plt.subplots(
        nrows=1, ncols=1, subplot_kw=dict(projection='3d'))

    ax2.plot_surface(*mesh, mesh_obj, cmap='viridis', alpha=.5)
    ax2.plot(x_min[0, 0], x_min[0, 1], y_min.item(), 'r*')
    # ax2.plot_trisurf(*data_ssa_input.T,
    #                  data_ssa_output.flatten(), cmap='viridis')
    fig2.tight_layout()

plt.show()
