from matplotlib import pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
from functools import partial

rng = np.random.default_rng(seed=0)
N = 10
sample1 = np.sort(stats.norm.rvs(size=int(N), random_state=rng))

test_mean = 0.5
test_var = 1.
known_params = {'loc': test_mean, 'scale': np.sqrt(test_var)}
# test_cdf = partial(stats.norm.cdf, loc=test_mean, scale=np.sqrt(test_var))
test_cdf = stats.norm(**known_params).cdf

test_ks = stats.ks_1samp(x=sample1, cdf=test_cdf)
test_ad = stats.anderson(x=sample1, dist='norm')
test_cvm = stats.cramervonmises(rvs=sample1, cdf=test_cdf)
test_gof = stats.goodness_of_fit(
    dist=stats.norm, known_params=known_params, data=sample1, statistic='ad'
)

# fig, ax = plt.subplots(1, 1)
# ax = sns.histplot(data=[sample1, sample2])
# fig.tight_layout()

y_grid = np.linspace(sample1.min(), sample1.max())
test_cdf_grid = test_cdf(y_grid)

fig, ax = plt.subplots(1, 1)
ax.step(sample1, np.arange(len(sample1)) / (len(sample1) - 1))
ax.plot(y_grid, test_cdf_grid, 'k--')
# ax.set_title(
#     'Anderson-Darling stat.: %.4f\nKolmogorov-Smirnov stat.: %.4f' % (
#         test_ad.statistic, test_ks.statistic)
# )
ax.set_title(
    'Cramér-von Mises p-value: % .4f\nKolmogorov-Smirnov p-value: % .4f\nGoodness-of-fit p-value: % .4f' % (
        test_cvm.pvalue, test_ks.pvalue, test_gof.pvalue)
)
ax.grid()
fig.tight_layout()

print(test_ks)
print(test_ad)
print(test_cvm)
print(test_gof)

plt.show()
