import f3dasm
import hydra
from wirebond_script import wirebond_opt
import time


@hydra.main(config_path=".", config_name="config")
def main(config):
    # If it is the first job in the array,
    # first create the designspace, then execute my_function on the designs.
    if config.hpc.jobid == 0:
        """Block 1: Design of Experiment"""

        # Filling the design space
        sampler = f3dasm.sampling.Sampler.from_yaml(config)
        data = f3dasm.ExperimentData.from_sampling(sampler)

        # Save input data
        input_data = data.get_input_data()
        input_data.to_csv('input.csv')

        """Block 2: Data Generation"""

        # Execute the data generation function
        data.run(wirebond_opt, kwargs={
                 "hyperparameters": config.hyperparameters
                 }, mode='cluster')

    # In any other case, the design has already been made
    # Therefore, load it from disk and run my_function on it.
    elif config.hpc.jobid > 0:
        # Retrieve the file from disk
        time.sleep(30)
        data = f3dasm.ExperimentData.from_file()
        data.run(wirebond_opt, mode='cluster')

    # Store the data generation function
    data.store(filename='spinodal_doe')


if __name__ == "__main__":
    main()
