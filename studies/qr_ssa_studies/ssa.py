import SALib
from matplotlib import pyplot as plt
import mfb
import numpy as np

N = 128
D = 3
data_fun_name = 'SobolGstar'
order = 1
calc_second_order = False

data_fun_class = mfb.functions.find_function(data_fun_name)
data_bounds = np.tile([0.0, 1.0], (D, 1))

data_fun = data_fun_class(
    dimensionality=D,
    scale_bounds=data_bounds,
    offset=False,
    seed=0,
)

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

# fig, axs = None, None
fig, axs = plt.subplots(
    nrows=D, ncols=1, sharex=True, figsize=(6, min(8, D * 2))
)

fig_conv, axs_conv = plt.subplots(
    nrows=1, ncols=1, sharex=True, figsize=(5, 5)
)

for form in ['wide', 'long']:

    data_ssa_input_list = []
    data_ssa_output_list = []
    for data_seed in range(10):
        # data_qr_input, data_ssa_input, data_sobol_input, data_sobol_ssa_input = mfb.sampling.generate_qr_ssadoe(
        _, data_ssa_input, _, _ = mfb.sampling.generate_qr_ssadoe(
            N=N,
            D=D,
            seed=data_seed,
            return_sobol=True,
            form=form,
            calc_second_order=calc_second_order,
        )
        data_ssa_input_list.append(data_ssa_input)

        data_ssa_output = data_fun(data_ssa_input)
        data_ssa_output_list.append(data_ssa_output.flatten())
        # data_sobol_ssa_output = data_fun(data_sobol_ssa_input)

    if D > 1:
        sp = SALib.ProblemSpec({
            'names': ['x%d' % i for i in range(D)],
            'bounds': data_bounds,
            'outputs': 'y'
        })

        for data_input, data_output, title in zip(
            # [data_ssa_input, data_sobol_ssa_input],
            # [data_ssa_output, data_sobol_ssa_output],
            # ['(Saltelli)', '(Sobol)'],
            [data_ssa_input_list,],
            [data_ssa_output_list,],
            ['(Saltelli)',]
        ):
            # for data_seed in range(10):
            # sp.set_samples(data_input[data_seed])
            # sp.set_results(data_output[data_seed])
            # sp.analyze_sobol(calc_second_order=calc_second_order)
            # if data_seed == 0:
            #     sp.plot()

            axs, axs_conv = mfb.sampling.plot_S1_convergence(
                dim=D,
                X_list=data_input,
                Y_list=data_output,
                axs=axs,
                axs_conv=axs_conv,
                sp=sp,
                order=order,
                offsets=offsets,
                form=form,
                calc_second_order=calc_second_order,
                # alpha=.01,
            )

if axs is not None:
    axs[-1].set_xlabel('No. of data points in Sobol\' analysis')
    fig.suptitle('SSA convergence')
    fig.tight_layout()

axs_conv.set_title('%s-%dD' % (data_fun_name, D))
axs_conv.set_xlabel('No. of data points in Sobol\' analysis')
axs_conv.set_ylabel('CMAE')
axs_conv.grid()
axs_conv.legend()
fig_conv.tight_layout()

# fig_conv.savefig(
#     '/home/leoguo/GitHub/MFB/studies/qr_ssa_studies/img/S1_conv_long_vs_wide_%s_%dD.svg' % (
#         data_fun_name, D)
# )

# Visualize function

if D == 1:
    plot_grid = np.linspace(0, 1, 200)[:, None]
    plot_obj = data_fun(plot_grid)
    fig, ax = plt.subplots(nrows=1, ncols=1)
    ax.plot(plot_grid, plot_obj)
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
    # ax.tripcolor(*data_ssa_input.T, data_ssa_output.flatten())
    fig.colorbar(c)
    fig.tight_layout()

    # surface plot
    fig2, ax2 = plt.subplots(
        nrows=1, ncols=1, subplot_kw=dict(projection='3d'))

    ax2.plot_surface(*mesh, mesh_obj, cmap='viridis')
    # ax2.plot_trisurf(*data_ssa_input.T,
    #                  data_ssa_output.flatten(), cmap='viridis')
    fig2.tight_layout()

plt.show()
