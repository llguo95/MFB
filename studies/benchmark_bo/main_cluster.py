import logging
import f3dasm
import hydra
from benchmark_bo_script2 import benchmark_bo_function
import time
import pandas as pd
import itertools
import numpy as np


@hydra.main(config_path=".", config_name="config2")
def main(config):
    # If it is the first job in the array,
    # first create the designspace, then execute my_function on the designs.
    if config.hpc.jobid == 0 and int(config.slurm.arrayid) == 0:
        """Block 1: Design of Experiment"""

        # Filling the design space
        # sampler = f3dasm.sampling.Sampler.from_yaml(config)
        # data = f3dasm.ExperimentData.from_sampling(sampler)

        design = f3dasm.Domain.from_yaml(yaml=config.design)
        data = f3dasm.ExperimentData(design=design)

        df_input = pd.DataFrame(
            columns=data.data.data.columns[:-1],
            data=list(itertools.product(
                *[parameter.categories for _, parameter in design.input_space.items()])),
        )

        df_input[('output', 'y_rec')] = np.nan

        query = "\
            ((regression_type == 'Sogpr'\
            and data_initial_doe_size_lf == 'None'\
            and data_target_corr == 'None'\
            and data_lf_cost == 'None'\
            and optimization_iterations == 'None')\
            or (regression_type != 'Sogpr'\
            and data_initial_doe_size_lf != 'None'\
            and data_target_corr != 'None'\
            and data_lf_cost != 'None'\
            and optimization_iterations != 'None'))\
            and not (not optimization_acquisition_type.str.contains('adaptive')\
            and optimization_input_distance_threshold_programming != 'None')\
        "

        df_input_query = df_input.loc[df_input.input.query(
            query).index].reset_index(drop=True)

        # df_input_filter2 = df_input.drop(
        #     df_input.loc[
        #         (df_input.input.regression_type == "Sogpr") &
        #         (df_input.input.data_lf_cost != "1.0")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter3 = df_input_filter2.drop(
        #     df_input_filter2.loc[
        #         ((df_input_filter2.input.regression_type == "MultitaskGPR") |
        #          (df_input_filter2.input.regression_type == "Cokgj")) &
        #         (df_input_filter2.input.data_lf_cost == "1.0")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter4 = df_input_filter3.drop(
        #     df_input_filter3.loc[
        #         (df_input_filter3.input.optimization_acquisition_type == "adaptive") &
        #         (df_input_filter3.input.optimization_hyperparameter_selection == "fixed")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter5 = df_input_filter4.drop(
        #     df_input_filter4.loc[
        #         (df_input_filter4.input.optimization_acquisition_type != "adaptive") &
        #         (df_input_filter4.input.optimization_hyperparameter_selection != "fixed")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter6 = df_input_filter5.drop(
        #     df_input_filter5.loc[
        #         ((df_input_filter5.input.optimization_input_distance_threshold != "no_threshold") |
        #          (df_input_filter5.input.optimization_input_distance_threshold_lf != "no_threshold")) &
        #         (df_input_filter5.input.optimization_hyperparameter_selection == "fixed")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter7 = df_input_filter6.drop(
        #     df_input_filter6.loc[
        #         (df_input_filter6.input.regression_gp_initialization == "False") &
        #         ((df_input_filter6.input.optimization_gpi_r2_threshold != "0.7") |
        #          (df_input_filter6.input.optimization_gpi_n_check_factor != "1.5"))
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter8 = df_input_filter7.drop(
        #     df_input_filter7.loc[
        #         (df_input_filter7.input.optimization_acquisition_type == "UpperConfidenceBound") &
        #         (df_input_filter7.input.optimization_hyperparameter_selection == "fixed") &
        #         (df_input_filter7.input.optimization_acquisition_beta != "2.0")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter9 = df_input_filter8.drop(
        #     df_input_filter8.loc[
        #         ((df_input_filter8.input.optimization_acquisition_type == "adaptive") |
        #          ((df_input_filter8.input.optimization_acquisition_type != "UpperConfidenceBound") &
        #          (df_input_filter8.input.optimization_hyperparameter_selection == "fixed"))) &
        #         (df_input_filter8.input.optimization_acquisition_beta != "0.0")
        #     ].index
        # ).reset_index(drop=True)

        # df_input_filter10 = df_input_filter9.loc[
        #     ((df_input_filter9.input.regression_gp_initialization == "False") |
        #      (df_input_filter9.input.regression_gp_initialization == "True") &
        #      (df_input_filter9.input.regression_covar_base_name == "MaternKernel"))
        # ].reset_index(drop=True)

        # df_input_filter14 = df_input_filter10.loc[
        #     ((df_input_filter10.input.optimization_input_distance_threshold == "no_threshold") &
        #      (df_input_filter10.input.optimization_input_distance_threshold_lf == "no_threshold")) |
        #     ((df_input_filter10.input.optimization_input_distance_threshold != "no_threshold") &
        #      (df_input_filter10.input.optimization_input_distance_threshold_lf != "no_threshold"))
        # ].reset_index(drop=True)

        # df_input_filter15 = df_input_filter14.loc[
        #     (df_input_filter14.input.regression_type == 'Sogpr') | (
        #         (df_input_filter14.input.data_lf_cost.astype(float) == 0.5) &
        #         (df_input_filter14.input.data_initial_doe_size_lf.astype(int) == 64) |
        #         (df_input_filter14.input.data_lf_cost.astype(float) == 0.25) &
        #         (df_input_filter14.input.data_initial_doe_size_lf.astype(int) == 128) |
        #         (df_input_filter14.input.data_lf_cost.astype(float) == 0.125) &
        #         (df_input_filter14.input.data_initial_doe_size_lf.astype(int) == 256)
        #     )
        # ].reset_index(drop=True)

        # df_input_filter16 = df_input_filter15

        # # df_input_filter16 = df_input_filter15.loc[
        # #     (df_input_filter15.input.optimization_acquisition_type == 'LogExpectedImprovement') &
        # #     (df_input_filter15.input.regression_covar_base_name == 'RBFKernel') |
        # #     (df_input_filter15.input.optimization_acquisition_type == 'LogProbabilityOfImprovement') &
        # #     (df_input_filter15.input.regression_covar_base_name == 'RQKernel') |
        # #     (df_input_filter15.input.optimization_acquisition_type == 'UpperConfidenceBound') &
        # #     (df_input_filter15.input.regression_covar_base_name == 'MaternKernel')
        # # ].reset_index(drop=True)

        # df_input_filter17 = df_input_filter16.loc[
        #     ((df_input_filter16.input.optimization_acquisition_type == 'LogExpectedImprovement') |
        #      (df_input_filter16.input.optimization_acquisition_type == 'UpperConfidenceBound') |
        #      (df_input_filter16.input.optimization_acquisition_type == 'adaptive')) &
        #     (df_input_filter16.input.optimization_acq_fidelity_terms == 'No_terms') |
        #     (df_input_filter16.input.optimization_acquisition_type == 'LogProbabilityOfImprovement') &
        #     (df_input_filter16.input.optimization_acq_fidelity_terms == 'CR_corr')
        # ].reset_index(drop=True)

        # # df_input_filter18 = df_input_filter17.loc[
        # #     ~ ((df_input_filter17.input.optimization_fidelity_selection_control == 'True') &
        # #        (df_input_filter17.input.optimization_fidelity_selection_adaptive == 'False')) &
        # #     ~ ((df_input_filter17.input.optimization_fidelity_selection_control == 'False') &
        # #        (df_input_filter17.input.optimization_fidelity_selection_adaptive == 'False') &
        # #        (df_input_filter17.input.regression_type == "MultitaskGPR"))
        # # ].reset_index(drop=True)

        # df_input_filter18 = df_input_filter17

        # df_input_filter19 = df_input_filter18.loc[
        #     ((df_input_filter18.input.data_initial_doe_size_hf.astype(int) == 128) & (
        #         df_input_filter18.input.data_reduction == 'no_reduction')) |
        #     ((df_input_filter18.input.data_initial_doe_size_hf.astype(int) == 64) & (
        #         df_input_filter18.input.data_reduction == 'STmax'))
        # ].reset_index(drop=True)

        # df_input_filter20 = df_input_filter19.loc[
        #     ((df_input_filter19.input.data_reduction == 'STmax') |
        #      (df_input_filter19.input.data_reduction == 'no_reduction') & (
        #         df_input_filter19.input.data_dimensionality_reduced.astype(int) == 1))
        # ].reset_index(drop=True)

        # # data_test = pd.read_csv(
        # #     '/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_v15/doe_data_test.csv', header=[0, 1], index_col=0
        # # )
        # # data_test_na = data_test.loc[~data_test.index.isin(
        # #     data_test.dropna().index)].reset_index(drop=True)

        data.add(data=df_input_query)

        # Save input data
        input_data = data.get_input_data()
        input_data.to_csv('input.csv')

        """Block 2: Data Generation"""

        # # Execute the data generation function
        # data.run(
        #     benchmark_bo_function, mode='cluster',
        # )

        while True:
            try:
                data.run(
                    benchmark_bo_function, mode='cluster',
                )
            except:
                continue
            else:
                break

    # In any other case, the design has already been made
    # Therefore, load it from disk and run my_function on it.
    elif not (config.hpc.jobid == 0 and int(config.slurm.arrayid) == 0):
        time.sleep(int(config.hpc.jobid) + int(config.slurm.arrayid))
        # Retrieve the file from disk
        data = None
        while data is None:
            try:
                data = f3dasm.ExperimentData.from_file()
            except:
                logging.error("Data not found. Retrying in 5 seconds...")
                time.sleep(5)
                pass

        while True:
            try:
                data.run(
                    benchmark_bo_function, mode='cluster',
                )
            except:
                continue
            else:
                break

    # # Store the data generation function
    # data.store(filename='benchmark_bo')


if __name__ == "__main__":
    main()
