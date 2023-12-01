import mfb
import matplotlib.pyplot as plt
import numpy as np

dimensionality = 1
aug_coeffs = [.3, .6, .9]
# aug_coeff = .25

fun = mfb.functions.AlpineN2(
    dimensionality=dimensionality,
    scale_bounds=np.tile([0.0, 1.0], (dimensionality, 1)),
    offset=False,
    )

def scale_factor(input_row: np.ndarray) -> np.ndarray:
    input_row_scaled = 4. * input_row - 1.
    return input_row_scaled

def warp(input_row: np.ndarray) -> np.ndarray:
    input_row = input_row ** 2
    return input_row


fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(8, 4), sharex=True, sharey=True,)
for j, uc_type in enumerate(['noise', 'bias']):
    for i, aug_coeff in enumerate(aug_coeffs):

        noise_augmentor = mfb.functions.NoiseInterpolator(
            noise_var=1.,
            aug_coeff=aug_coeff,
        )

        scale_augmentor = mfb.functions.Scale(
            scale_factor=scale_factor,
            aug_coeff=aug_coeff,
        )

        warp_augmentor = mfb.functions.Warp(
            warp=warp,
            aug_coeff=aug_coeff,
        )

        noisy_fun = mfb.functions.NoisyBaseFun(
            base_fun=fun,
            noise_augmentor=noise_augmentor
        )

        biased_fun = mfb.functions.BiasedBaseFun(
            base_fun=fun,
            scale_augmentor=scale_augmentor,
            warp_augmentor=None,
        )

        x = np.linspace(0, 1, 500)[:, None]
        y = fun(x)
        y_noise = noisy_fun(x)
        y_bias = biased_fun(x)

        rho_noise = np.corrcoef(x=y.flatten(), y=y_noise.flatten())[0, 1]
        rho_bias = np.corrcoef(x=y.flatten(), y=y_bias.flatten())[0, 1]

        print("Noise correlation = %.3f" % rho_noise)
        print("Bias correlation = %.3f" % rho_bias)

        axs[j, i].plot(x, y, 'k--', label='High-fidelity (objective)')
        if uc_type == 'bias':
            axs[j, i].plot(x, y_bias, color='red', label='Low-fidelity (bias)', alpha=.5)
            # axs[i].set_title("Corr. = %.3f" % rho_bias)
        else:
            axs[j, i].plot(x[::4], y_noise[::4], '.', color='red', label='Low-fidelity (noise)', alpha=.5)
            # axs[i].set_title("Corr. = %.3f" % rho_noise)
        
        if i == 2:
            axs[j, i].legend(fontsize=8)

        if j == 0:
            axs[j, i].set_title('Aug. coeff. = %.1f' % aug_coeff)

plt.tight_layout()

plt.savefig("studies/multi-fidelity/outputs/img/fidelity_subplots.svg")

plt.show()