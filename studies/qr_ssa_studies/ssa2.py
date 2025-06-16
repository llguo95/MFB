import SALib
import f3dasm
from matplotlib import pyplot as plt
import seaborn as sns
import mfb
import numpy as np
import pandas as pd

D = 3
N = 64
numsamples = N * (D + 2)
data_fun_name = 'SobolGstar'
calc_second_order = False
data_seed = 0

data_fun_class = mfb.functions.find_function(data_fun_name)
data_bounds = np.tile([0., 1.], (D, 1))

data_fun = data_fun_class(
    dimensionality=D,
    scale_bounds=data_bounds,
    offset=False,
    seed=data_seed,
)

Vi_target = np.array([1., .1, .1,]) / 1e1
V_target = np.prod(1 + Vi_target) - 1
S1_target = Vi_target / V_target
ST_target = Vi_target / V_target * np.prod(1 + Vi_target) / (1 + Vi_target)

data_fun.set_Vi_target(Vi_target=Vi_target)

domain = f3dasm.make_nd_continuous_domain(
    bounds=data_bounds,
    dimensionality=D,
)

sampler = mfb.sampling.SaltelliSequence_torch(design=domain, seed=0,)
samples = sampler.get_samples(numsamples=numsamples)
samples_output = data_fun(samples.get_input_data())
samples.add_output(output=samples_output)

sp = SALib.ProblemSpec({
    'names': [f'$x_{i + 1}$' for i in range(D)],
    'bounds': data_bounds,
    'outputs': ['y']
})

X = samples.get_input_data().values
y = samples.get_output_data().values.flatten()

data = samples.data.data

sp.set_samples(X[:len(X) - len(X) % (D + 2)])
sp.set_results(y[:len(X) - len(X) % (D + 2)])

sp.analyze_sobol(calc_second_order=calc_second_order)
# sp.plot()
# plt.tight_layout()
df_sp = pd.DataFrame(sp.analysis, index=sp['names'])
df_sp.index.name = 'design parameter'
df_sp = df_sp.assign(S1_target=S1_target).assign(ST_target=ST_target)

fig, axs = plt.subplots(nrows=2, ncols=1, figsize=(3, 4), sharex=True)

for i, order in enumerate(['1', 'T']):
    ax = axs[i]

    g_sp = sns.barplot(
        data=df_sp,
        x=df_sp.index,
        y=f'S{order}',
        linewidth=2.5,
        ax=ax,
    )

    g_sp.errorbar(
        x=df_sp.index,
        y=df_sp[f'S{order}'],
        yerr=df_sp[f'S{order}_conf'],
        color='k',
        fmt='none',
        capsize=7
    )

    ax.scatter(
        x=df_sp.index,
        y=df_sp[f'S{order}_target'],
    )

    subscript = [r'{i}', r'{T_i}'][order == 'T']
    ax.set_ylabel(f'$S_{subscript}$')
    ax.grid(axis='y')
fig.tight_layout()

# fig.savefig('Dissertation-draft/img/diagrams/SobolGstar_S.svg')

g = sns.pairplot(
    data=data,
    x_vars=data.columns[:-1],
    y_vars=data.columns[-1:]
)

for i, (ax, lbl) in enumerate(zip(g.axes.flatten(), sp['names'])):
    if i == 0:
        ax.set_ylabel('$f(\\mathbf{x})$')
    ax.set_xlabel(f'{lbl}')

# g.savefig('Dissertation-draft/img/diagrams/SobolGstar_data.svg')

plt.show()
