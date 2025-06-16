import mfb
import f3dasm
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix

domain = f3dasm.make_nd_continuous_domain(
    bounds=np.array([[0., 1.,], [0., 1.,]]),
    dimensionality=2,
)

sampler_dict = {
    'Sobol': mfb.sampling.SobolSequence_torch(design=domain, seed=0,),
    # 'Saltelli': mfb.sampling.SaltelliSequence_torch(design=domain, seed=0,),
    # 'Latin': f3dasm.sampling.LatinHypercube(design=domain,),
    # 'Random': f3dasm.sampling.RandomUniform(design=domain, seed=0,),
    # 'Grid': mfb.sampling.Grid(design=domain, seed=0),
}

numsamples_list = [
    32,
    64,
    128,
]

markers = ['s', '^']

exploit = True

for sampler_name in sampler_dict.keys():
    for j, numsamples in enumerate(numsamples_list):
        samples = sampler_dict[sampler_name].get_samples(numsamples=numsamples)

        samples_input = samples.get_input_data()

        x = samples_input.x0
        y = samples_input.x1

        dist_mat = distance_matrix(samples_input, samples_input)
        dist_min_list = []
        for dist_row in dist_mat:
            dist_row_min = dist_row[dist_row > 0.].min()
            dist_min_list.append(dist_row_min)
        dist_median = np.median(dist_min_list)

        fig, ax = plt.subplots(1, 1, figsize=(3, 3))

        for i in range(len(y)):
            circ_i = plt.Circle((x[i], y[i]), dist_median *
                                0.33, color='r', alpha=.15,)

            circ_j = plt.Circle((x[i], y[i]), dist_median *
                                0.67, color='r', alpha=.15,)

            circ_k = plt.Circle((x[i], y[i]), dist_median,
                                color='k', alpha=.15,)

            if exploit:
                # ax.add_patch(circ_i)
                # ax.add_patch(circ_j)
                ax.add_patch(circ_k)

        if sampler_name in ['Sobol', 'Saltelli'] and not exploit:
            ax.plot(
                x[:numsamples_list[0]],
                y[:numsamples_list[0]],
                lw=0,
                marker='o',
                markeredgecolor='k',
            )

            if j > 0:
                for k in range(j):
                    ax.plot(
                        x[numsamples_list[k]:numsamples_list[k + 1]],
                        y[numsamples_list[k]:numsamples_list[k + 1]],
                        lw=0,
                        marker=markers[k],
                        markeredgecolor='k',
                    )
        else:
            ax.plot(
                x,
                y,
                lw=0,
                color='k',
                marker='.',
            )

        ax.set_xlim([0., 1.])
        ax.set_ylim([0., 1.])
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        fig.tight_layout()

        if not exploit:
            if sampler_name in ['Sobol', 'Saltelli']:
                pass
                # fig.savefig(
                #     f"Dissertation-draft/img/diagrams/{sampler_name}_N{numsamples}_add.svg"
                # )
            else:
                pass
                # fig.savefig(
                #     f"Dissertation-draft/img/diagrams/{sampler_name}_N{numsamples}.svg"
                # )
        else:
            pass
            # fig.savefig(
            #     f"Dissertation-draft/img/diagrams/{sampler_name}_N{numsamples}_exploit.svg"
            # )

plt.show()
