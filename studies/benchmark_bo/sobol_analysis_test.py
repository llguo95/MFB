from matplotlib import pyplot as plt
from mfb.sampling.ssadoe import qrdoe_to_ssadoe, generate_qr_ssadoe
import pandas as pd
import numpy as np
import SALib

qr_sequence, saltelli_sequence = generate_qr_ssadoe(N=1, D=2, seed=0)

df = pd.read_csv(
    '/home/leoguo/GitHub/MFB/studies/benchmark_bo/sobol_sampling/Sphere_seed_0.csv', header=[0, 1], index_col=0
)[:32]
qrdoe = df.input.values
qrdoe = np.reshape(np.arange(len(qrdoe.flatten())), qrdoe.shape)

groups = False
# groups = [
#     '1',
#     '2',
#     '1',
#     '3',
#     '2',
# ]

ssadoe = qrdoe_to_ssadoe(qrdoe=qrdoe, groups=groups)

dim = len(df.input.columns)

sp = SALib.ProblemSpec({
    'names': ['x0', 'x1', 'x2', 'x3', 'x4'],
    'bounds': [[0., 1.]] * dim,
    'outputs': ['y']
})

X = df.input.values
Y = df.output.values.flatten()

sp.set_samples(X[:len(X) - len(X) % (dim + 2)])
sp.set_results(Y[:len(X) - len(X) % (dim + 2)])

sp.analyze_sobol(calc_second_order=False)
print(sp)

axes = sp.plot()
plt.suptitle('Sobol\' analysis')
plt.tight_layout()

s1_list_trials = []
for trial in range(10):
    s1_list = []
    for i in range(1, (len(X) - len(X) % (dim + 2)) // (dim + 2)):

        indices = np.random.choice(len(X), size=(dim + 2) * i)
        index = int(np.random.choice(len(X) - (dim + 2) * i, size=1))
        sp.set_samples(X[index:index + (dim + 2) * i])
        sp.set_results(Y[index:index + (dim + 2) * i])

        sp.analyze_sobol(calc_second_order=False)
        s1_list.append(sp.analysis['S1'])
    s1_list_trials.append(s1_list)

median = np.median(s1_list_trials, axis=0)
q1 = np.quantile(s1_list_trials, axis=0, q=.25)
q3 = np.quantile(s1_list_trials, axis=0, q=.75)
upper_whisker = q3 + 1.5 * (q3 - q1)
lower_whisker = q1 - 1.5 * (q3 - q1)

fig, axs = plt.subplots(dim, 1, sharex=True)

for j in range(dim):
    axs[j].plot(
        (dim + 2) * np.arange(1, (len(X) - len(X) % (dim + 2)) // (dim + 2)),
        median[:, j],
        color='b', label='median'
    )
    axs[j].fill_between(
        (dim + 2) * np.arange(1, (len(X) - len(X) % (dim + 2)) // (dim + 2)),
        q1[:, j], q3[:, j], alpha=.25,
        color='b', label='IQR'
    )
    axs[j].fill_between(
        (dim + 2) * np.arange(1, (len(X) - len(X) % (dim + 2)) // (dim + 2)),
        lower_whisker[:, j], upper_whisker[:, j], alpha=.1,
        color='b', label='1.5 x IQR'
    )
    axs[j].set_ylim([-1.5, 1.5])
    axs[j].set_title(sp['names'][j])
    axs[j].set_ylabel('S1')
    axs[j].grid()

axs[-1].set_xlabel('No. of data points in Sobol\' analysis')
plt.tight_layout()

plt.show()
