import f3dasm
import hydra
from wirebond_script import wirebond_function
import time
import pandas as pd
import itertools
import numpy as np


@hydra.main(config_path=".", config_name="config")
def main(config):
    # If it is the first job in the array,
    # first create the designspace, then execute my_function on the designs.
    if config.hpc.jobid == 0:
        """Block 1: Design of Experiment"""

        # Filling the design space
        # sampler = f3dasm.sampling.Sampler.from_yaml(config)
        # data = f3dasm.ExperimentData.from_sampling(sampler)

        design = f3dasm.Domain.from_yaml(yaml=config.design)

        data = f3dasm.ExperimentData(design=design)

        df_input = pd.DataFrame(
            columns=data.data.data.columns[:3],
            data=list(itertools.product(
                *[parameter.categories for _, parameter in design.input_space.items()])),
        )

        df_input[('output', 'WThk_rec')] = np.nan
        df_input[('output', 'FL_rec')] = np.nan
        df_input[('output', 'max_AEPS_rec')] = np.nan

        data.add(data=df_input)

        # Save input data
        input_data = data.get_input_data()
        input_data.to_csv('input.csv')

        """Block 2: Data Generation"""

        # Execute the data generation function
        data.run(wirebond_function, kwargs={
            "hyperparameters": config.hyperparameters,
        }, mode='cluster')

    # In any other case, the design has already been made
    # Therefore, load it from disk and run my_function on it.
    elif config.hpc.jobid > 0:
        # Retrieve the file from disk
        time.sleep(30)
        data = f3dasm.ExperimentData.from_file()
        data.run(wirebond_function, kwargs={
            "hyperparameters": config.hyperparameters,
        }, mode='cluster')

    # Store the data generation function
    data.store()


if __name__ == "__main__":
    main()
