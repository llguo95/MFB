import f3dasm
import hydra
from wirebond_doe_script import wirebond_function_4D_constrain, wirebond_function_5D
import time
import pandas as pd


@hydra.main(config_path=".", config_name="config_5D")
def main(config):
    # If it is the first job in the array,
    # first create the designspace, then execute my_function on the designs.
    if config.hpc.jobid == 0:
        """Block 1: Design of Experiment"""

        # Filling the design space
        sampler = f3dasm.sampling.Sampler.from_yaml(config)
        data = f3dasm.ExperimentData.from_sampling(sampler)

        dfs = [data.data.data.replace(to_replace='1.1', value=MeshSize_XY)
               for MeshSize_XY in ['1.55', '1.91']]

        data = f3dasm.ExperimentData(design=data.design)

        for df in dfs:
            data.add(df)

        if config.name == "config_4D_constrain":
            filter_1 = data.data.data.loc[
                4 * data.data.data.input.Foot_Length +
                2 * data.data.data.input.Loop_Length <= 14.5
            ]
            filter_2 = filter_1.loc[
                4 * filter_1.input.Foot_Length +
                2 * filter_1.input.Loop_Length >= 5.9
            ]
            data.data.data = filter_2.reset_index(drop=True)

        # Save input data
        input_data = data.get_input_data()
        input_data.to_csv('input.csv')

        """Block 2: Data Generation"""

        # Execute the data generation function
        data.run(wirebond_function_5D, mode='cluster')

    # In any other case, the design has already been made
    # Therefore, load it from disk and run my_function on it.
    elif config.hpc.jobid > 0:
        # Retrieve the file from disk
        time.sleep(30)
        data = f3dasm.ExperimentData.from_file()
        data.run(wirebond_function_5D, mode='cluster')

    # Store the data generation function
    data.store(filename='wirebond_4D_constrain')


if __name__ == "__main__":
    main()
