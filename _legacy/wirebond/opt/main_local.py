import f3dasm
import hydra
from wirebond_script import wirebond_opt, wirebond_function
import time
import pandas as pd
import itertools
import numpy as np


@hydra.main(config_path=".", config_name="config")
def main(config):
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

    df_input[('output', 'history')] = np.nan

    data.add(data=df_input)

    # Save input data
    input_data = data.get_input_data()
    input_data.to_csv('input.csv')

    """Block 2: Data Generation"""

    # Execute the data generation function
    data.run(wirebond_function, kwargs={
        "hyperparameters": config.hyperparameters,
    }, mode='cluster')

    # Store the data to a file
    data.store()


if __name__ == "__main__":
    main()
