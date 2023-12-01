import logging
import f3dasm
import hydra
from spinodal_script import spinodal_function
import time
import pandas as pd


@hydra.main(config_path=".", config_name="config")
def main(config):
    # If it is the first job in the array,
    # first create the designspace, then execute my_function on the designs.
    if config.hpc.jobid == 0:
        """Block 1: Design of Experiment"""

        # Filling the design space
        sampler = f3dasm.sampling.Sampler.from_yaml(config)
        data = f3dasm.ExperimentData.from_sampling(sampler)

        # # Time measuring experiment
        # data = f3dasm.ExperimentData(design=data.design)

        # df = pd.read_csv(
        #     "/home/leoguo/GitHub/MFB/studies/spinodal/doe/custom_doe_time.csv", header=[0, 1], index_col=0)

        # data.add(df)

        # # Extra res20 points experiment
        # df = data.data.data[200:].reset_index(drop=True)
        # data = f3dasm.ExperimentData(design=data.design)
        # data.add(df)

        # Save input data
        input_data = data.get_input_data()
        input_data.to_csv('/home/leoguo/ownCloud - Leo Guo@surfdrive.surf.nl/Data/Spinodal/clean/grid_does/input_%d.csv' % config.sampler.seed)

        """Block 2: Data Generation"""

        # Execute the data generation function
        data.run(spinodal_function, mode='cluster',
                 kwargs={"pbs_jobid": config.pbs_jobid})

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

        data = f3dasm.ExperimentData.from_file()
        data.run(spinodal_function, mode='cluster',
                 kwargs={"pbs_jobid": config.pbs_jobid})

    # # Store the data generation function
    # data.store(filename='spinodal_doe')


if __name__ == "__main__":
    main()
