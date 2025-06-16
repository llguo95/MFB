from typing import List
import f3dasm
import mfb
import pandas as pd
import numpy as np
import SALib
import matplotlib.pyplot as plt


def data_analysis(
    data_paths: List[str] = None,
    data_input_bounds: np.ndarray = None,
    regression_type: str = None,
):

    for data_path in data_paths:
        data_df = pd.read_csv(data_path, header=[0, 1], index_col=0)
        data_input = data_df.input.values
        data_input_scaled = (data_input - data_input_bounds[:, 0]) / (
            data_input_bounds[:, 1]-data_input_bounds[:, 0])
        data_output = data_df.output.values
        data_output_scaled = (
            data_output - np.mean(data_output)) / np.std(data_output)

        ########################
        # Sensitivity analysis #
        ########################

        # TODO: assert data to be in a specific format

        sp = SALib.ProblemSpec({
            'names': data_df.input.columns,
            'bounds': data_input_bounds,
            'outputs': data_df.output.columns,
        })

        sp.set_samples(data_input)
        sp.set_results(data_output.flatten())

        sp.analyze_sobol(calc_second_order=False)

        axes = sp.plot()
        plt.suptitle('Low fidelity (mesh res. = 20)')
        plt.tight_layout()

    ###############################
    # Gaussian process regression #
    ###############################

    data_parameter_domain = f3dasm.make_nd_continuous_domain(
        bounds=data_input_bounds,
        dimensionality=len(data_input_bounds),
    )

    regression_class = getattr(mfb.machinelearning.gpr, regression_type)

    samples = f3dasm.ExperimentData(design=data_parameter_domain)
    samples.add_numpy_arrays(
        input=data_input_scaled,
        output=data_output_scaled
    )

    # regressor = regression_class(
    #     train_data=regression_train_data,
    #     design=data_parameter_domain,
    #     parameter=regression_parameters,
    # )


if __name__ == "__main__":
    data_paths = [
        '/home/leoguo/GitHub/MFB/studies/_datasets/8D/saltelli/Borehole_seed0_N640.csv',
    ]
    data_input_bounds = np.array([
        [.05, .15],  # r_w
        [100., 50000.],  # r
        [63070, 115600.],  # T_u
        [990., 1110.],  # H_u
        [63.1, 116.],  # T_l
        [700., 820.],  # H_l
        [1120., 1680.],  # L
        # [9855., 12045.],  # K_w, also [1500., 15000.] is used
        [1500., 15000.],  # K_w, also [9855., 12045.] is used
    ])
    regression_type = 'Sogpr'

    data_analysis(
        data_paths=data_paths,
        data_input_bounds=data_input_bounds,
        regression_type=regression_type,
    )

    plt.show()
