import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import f3dasm

# df = pd.read_csv('studies/benchmark_bo/outputs/post_processing/benchmark_bo_data.csv', header=[0, 1], skipinitialspace=True)

def bo_benchmark_postprocess_box(df):
    df_sf = df[df.input.regressor_name == 'Sogpr']
    df_mf = df[df.input.regressor_name != 'Sogpr']

    for k, aug_type_k in enumerate(['noise', 'bias']):
        title = '%s augmentation' % (aug_type_k)
        fig, axs = plt.subplots(nrows=2, ncols=2, sharey=True, num=title)
        plt.suptitle(title)
        data_k = df_mf[df_mf[('input', 'aug_type')] == aug_type_k]
        for i, dimensionality_i in enumerate([1, 3]):
            data_k_i = data_k[data_k[('input', 'dimensionality')] == dimensionality_i]
            data_sf = df_sf[df_sf[('input', 'dimensionality')] == dimensionality_i]
            for j, lf_cost_j in enumerate([0.1, 0.7]):
                data_k_i_j = data_k_i[data_k_i[('input', 'lf_cost')] == lf_cost_j]

                rec_sf_formatted = np.tile(np.repeat(data_sf.output.history, 2), 1)
                y = data_k_i_j.output.history / rec_sf_formatted

                sns.boxplot(ax=axs[i, j], data=data_k_i_j, y=y, x=data_k_i_j.input.aug_coefficient, hue=data_k_i_j.input.regressor_name)

                if i == 0 and j == 0:
                    axs[i, j].legend(fontsize=6)
                else:
                    axs[i, j].get_legend().remove()

                if j == 0 or i == 2:
                    axs[i, j].set_ylabel('Improvement')
                    axs[i, j].set_xlabel('Augmentation coefficient')

                    if j == 0:
                        axs[i, j].set_xlabel('')
                    if i == 2:
                        axs[i, j].set_ylabel('')

                    if j == 0 and i == 2:
                        axs[i, j].set_ylabel('Improvement')
                        axs[i, j].set_xlabel('Augmentation coefficient')
                else:
                    axs[i, j].set_xlabel('')
                    axs[i, j].set_ylabel('')

                axs[i, j].set_ylim([0., 2.])
                axs[i, j].set_title('d = %d, lf_cost = %.1f' % (dimensionality_i, lf_cost_j), fontsize=9)

                axs[i, j].axhline(y=1.0, color='r', linestyle='--', linewidth=0.7)
        plt.tight_layout()
        # plt.savefig('studies/benchmark_bo/outputs/post_processing/img/' + title + '.svg')

    plt.show()