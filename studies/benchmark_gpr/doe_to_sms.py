import gpytorch
import mfb
import matplotlib.pyplot as plt
import torch

# qr_sequence, saltelli_sequence, sobol_sequence = mfb.sampling.generate_qr_ssadoe(
sequences = mfb.sampling.generate_qr_ssadoe(
    N=32, D=2, return_sobol=True
)

for name, sequence in zip(['qr', 'ssa', 'sobol'], sequences):
    fig, ax = plt.subplots(nrows=1, ncols=1)
    ax.scatter(sequence[:, 0], sequence[:, 1])
    ax.set_aspect('equal')
    ax.set_title(name)
    fig.tight_layout()

    # #####################
    # # Regression result #
    # #####################

    # # Regression-related
    # # derivative

    # regressor = regression_class(
    #     train_data=regression_train_data,
    #     design=data_parameter_domain,
    #     parameter=regression_parameters,
    # )

    # surrogate = regressor.train(
    #     fix_name_value_list=fix_name_value_list,
    # )

    # if visualize_mll:
    #     plot_mll(model=surrogate.model, train_x=regressor.train_x,
    #              train_y_scaled=regressor.train_y, regression_type=regression_type)

    # with torch.no_grad(), gpytorch.settings.fast_pred_var():
    #     observed_pred = surrogate.predict(test_x=test_x, scalers=scalers)
    # if regression_type == 'Cokgd':
    #     observed_pred = observed_pred[1]
    # if regression_type in ['Cokgj', 'MultitaskGPR']:
    #     exact_y = data_fun(test_x[1])
    # else:
    #     exact_y = data_fun(test_x)

    # df = mfb.utils.gp_metrics(
    #     scaler=scaler,
    #     exact_y=exact_y.flatten(),
    #     observed_pred=observed_pred,
    # )

    # if regression_type == 'Sogpr':
    #     scalers = scalers[1]

    # if visualize_gpr:
    #     mfb.utils.plot_iteration(
    #         function=data_fun,
    #         train_data=regression_train_data,
    #         surrogate=surrogate,
    #         scaler=scalers,
    #         scale_training_data=True,
    #         regression_type=regression_type,
    #     )

    # if regression_type != 'Sogpr':
    #     y_lf = regression_train_data[0].get_output_data().values
    #     y_hf = regression_train_data[1].get_output_data().values

    #     n_min = min(len(y_lf), len(y_hf))

    #     fidelity_corrcoeff = np.corrcoef(
    #         y_lf[:n_min].flatten(), y_hf[:n_min].flatten())

    #     design.set('fidelity_corrcoeff', fidelity_corrcoeff[0, 1])
    # else:
    #     design.set('fidelity_corrcoeff', 1.)

    # design.set('mse', df['2']['mean p-error'])
    # design.set('r2', df['2']['R^2_p'])

plt.show()
