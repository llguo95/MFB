import logging
import f3dasm
import hydra
# from benchmark_gpr_script_spinodal import benchmark_gpr_function
from benchmark_gpr_script_compas import benchmark_gpr_function
import time
import pandas as pd
import itertools
import numpy as np


@hydra.main(config_path=".", config_name="config_spinodal")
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

        df_input[('output', 'r2')] = np.nan

        # Filter out redundant Sogpr related experiments
        df_input_filter = df_input.drop(
            df_input.loc[
                ((df_input.input.data_training_size_lf !=
                 df_input.input.data_training_size_lf.unique()[0])) &
                (df_input.input.regression_type == 'Sogpr')
            ].index
        ).reset_index(drop=True)

        # Filter out excessive MLL slices
        df_input_filter = df_input_filter[
            np.sum(
                df_input_filter.input.values[:, -9:].astype(int), axis=1
            ) <= 1
        ].reset_index(drop=True)

        data.add(data=df_input_filter)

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
                    benchmark_gpr_function, mode='cluster',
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
                    benchmark_gpr_function, mode='cluster',
                )
            except:
                continue
            else:
                break

    # # Store the data generation function
    # data.store(filename='benchmark_bo')


if __name__ == "__main__":
    main()
