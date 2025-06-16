import logging
import os
import shutil
import f3dasm
import hydra
import pandas as pd
from spinodal_script import spinodal_function
import time


@hydra.main(config_path=".", config_name="config")
def main(config):
    if config.hpc.jobid == 0:
        """Block 1: Design of Experiment"""

        # Building (Saltelli) sampler
        sampler = f3dasm.sampling.Sampler.from_yaml(config)

        # Sampling from the sampler
        data_gen = f3dasm.ExperimentData.from_sampling(sampler)

        # Set to True if you want to filter your doe
        filter = False

        if filter:
            design = f3dasm.Domain.from_yaml(yaml=config.design)
            data = f3dasm.ExperimentData(design=design)
            # data.add_numpy_arrays(
            #     data_gen.data.data.iloc[96:].input.reset_index(drop=True))

            df = pd.read_csv(
                'custom_doe_opt_eval.csv', header=[0, 1], index_col=0
            )
            data.add_numpy_arrays(
                # df[df.output.EA == 'ERROR'].input.reset_index(drop=True)
                df.input.reset_index(drop=True)
            )
        else:
            data = data_gen

        # Save input data
        input_data = data.get_input_data()
        input_data.to_csv('input_data.csv')

        """Block 2: Data Generation"""

        # Execute the data generation function
        while True:
            try:
                data.run(spinodal_function, mode='cluster',
                         kwargs={"pbs_jobid": config.pbs_jobid})
            except:
                continue
            else:
                break

    # In any other case, the design has already been made
    # Therefore, load it from disk and run my_function on it.
    elif config.hpc.jobid > 0:
        time.sleep(int(config.hpc.jobid))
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
                data.run(spinodal_function, mode='cluster',
                         kwargs={"pbs_jobid": config.pbs_jobid})
            except:
                continue
            else:
                break


if __name__ == "__main__":
    if os.path.exists('/home/leoguo/GitHub/CELLCOMP/OptComp/0'):
        shutil.rmtree('/home/leoguo/GitHub/CELLCOMP/OptComp/0')
    main()
