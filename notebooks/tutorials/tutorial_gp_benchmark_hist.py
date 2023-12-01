import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import f3dasm
import mfb

# df = pd.read_csv('studies/benchmark_gpr/outputs/post_processing/benchmark_gp_data.csv', header=[0, 1], skipinitialspace=True)

def gpr_benchmark_postprocess_hist(df):
    df[('input', 'is_multimodal')] = [mfb.functions.find_function(name).multimodal for name in df.input.function_name.values]

    df_sf = df[df.input.regressor_name == 'Sogpr']
    df_mf = df[df.input.regressor_name != 'Sogpr']


    fig, axs = plt.subplots(nrows=2, ncols=1, sharex=True, sharey=True, figsize=(5, 5))
    for l, is_multimodal_l in enumerate([True, False]):
        data_l = df_mf[df_mf[('input', 'is_multimodal')] == is_multimodal_l]
        data_l_sf = df_sf[df_sf[('input', 'is_multimodal')] == is_multimodal_l]
        for k, aug_type_k in enumerate(['noise']):
            title = '%s augmentation' % (aug_type_k)
            data_k = data_l[data_l[('input', 'aug_type')] == aug_type_k]
            for i, dimensionality_i in enumerate([3]):
                data_k_i = data_k[data_k[('input', 'dimensionality')] == dimensionality_i]
                data_sf = data_l_sf[data_l_sf[('input', 'dimensionality')] == dimensionality_i]
                for j, hf_fraction_replaced_j in enumerate([0.8]):
                    data_k_i_j = data_k_i[data_k_i[('input', 'hf_fraction_replaced')] == hf_fraction_replaced_j]
                    data_k_i_j = data_k_i_j[data_k_i_j[('input', 'aug_coefficient')] == 0.9]

                    r2_sf_formatted = np.tile(np.repeat(data_sf.output.r2, 1), 3)
                    y = (1 - r2_sf_formatted) / (1 - data_k_i_j.output.r2)

                    sns.histplot(ax=axs[l], data=data_k_i_j, x=np.log(y), binwidth=.2, hue=data_k_i_j.input.regressor_name, legend=False)
                    axs[l].axvline(x=0., color='r', linestyle='--', linewidth=1.5)


                    axs[l].set_title(['Multimodal', 'Unimodal'][l])

                    if l == 0:
                        axs[l].legend(['Improvement threshold', 'cokgd', 'Multi-task', 'Cokriging'])

                    if l == 1:
                        axs[l].set_xlabel('log improvement')

    plt.tight_layout()

    plt.show()

def gpr_benchmark_postprocess_box(df):
    df[('input', 'is_multimodal')] = [mfb.functions.find_function(name).multimodal for name in df.input.function_name.values]

    df_sf = df[df.input.regressor_name == 'Sogpr']
    df_mf = df[df.input.regressor_name != 'Sogpr']

    for l, is_multimodal_l in enumerate([True, False]):
        data_l = df_mf[df_mf[('input', 'is_multimodal')] == is_multimodal_l]
        data_l_sf = df_sf[df_sf[('input', 'is_multimodal')] == is_multimodal_l]
        for k, aug_type_k in enumerate(['noise', 'bias']):
            title = '%s augmentation, multimodal = %s' % (aug_type_k, str(is_multimodal_l))
            fig, axs = plt.subplots(nrows=3, ncols=3, sharey=True, num=title)
            plt.suptitle(title)
            data_k = data_l[data_l[('input', 'aug_type')] == aug_type_k]
            for i, dimensionality_i in enumerate([1, 2, 3]):
                data_k_i = data_k[data_k[('input', 'dimensionality')] == dimensionality_i]
                data_sf = data_l_sf[data_l_sf[('input', 'dimensionality')] == dimensionality_i]
                for j, hf_fraction_replaced_j in enumerate([0.2, 0.5, 0.8]):
                    data_k_i_j = data_k_i[data_k_i[('input', 'hf_fraction_replaced')] == hf_fraction_replaced_j]
                    data_k_i_j = data_k_i_j[data_k_i_j[('input', 'regressor_name')] != 'Cokgd']

                    r2_sf_formatted = np.tile(np.repeat(data_sf.output.r2, 3), 2)
                    y = (1 - r2_sf_formatted) / (1 - data_k_i_j.output.r2)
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

                    axs[i, j].set_ylim([0.01, 100])
                    axs[i, j].set_yscale('log')
                    axs[i, j].set_title('d = %d, hfr = %.1f' % (dimensionality_i, hf_fraction_replaced_j), fontsize=9)

                    axs[i, j].axhline(y=1.0, color='r', linestyle='--', linewidth=0.7)
            plt.tight_layout()

    plt.show()