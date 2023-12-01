import f3dasm
import hydra
from spinodal_script import spinodal_function
instantiate = hydra._internal.instantiate._instantiate2.instantiate


@hydra.main(config_path=".", config_name="config")
def main(config):
    """Block 1: Design of Experiment"""

    # Filling the design space
    sampler = f3dasm.sampling.Sampler.from_yaml(config)
    data = f3dasm.ExperimentData.from_sampling(sampler)

    # Save input data
    input_data = data.get_input_data()
    input_data.to_csv('input.csv')

    """Block 2: Data Generation"""

    # Execute the data generation function
    data.run(spinodal_function, mode='sequential')

    # Store the data to a file
    data.store(filename='spinodal_doe')


if __name__ == "__main__":
    main()
