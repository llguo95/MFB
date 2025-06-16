import logging
import f3dasm
import hydra
from bandits_script import bandits_function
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
            columns=data.data.data.columns[:-1],
            data=list(itertools.product(
                *[parameter.categories for _, parameter in design.input_space.items()])),
        )

        data.add(data=df_input)

        # # Save input data
        # input_data = data.get_input_data()
        # input_data.to_csv('input.csv')

        """Block 2: Data Generation"""

        while True:
            try:
                data.run(
                    bandits_function, mode='cluster',
                )
            except:
                continue
            else:
                break

    # In any other case, the design has already been made
    # Therefore, load it from disk and run my_function on it.
    elif config.hpc.jobid > 0:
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
                    bandits_function, mode='cluster',
                )
            except:
                continue
            else:
                break


if __name__ == "__main__":
    main()
