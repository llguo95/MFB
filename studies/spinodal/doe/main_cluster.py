import logging
import os
import shutil
import f3dasm
import hydra
import numpy as np
import mfb
from spinodal_script import spinodal_function
import time


@hydra.main(config_path=".", config_name="config")
def main(config):
    if config.hpc.jobid == 0:
        """Block 1: Design of Experiment"""

        # Filling the design space
        sampler = f3dasm.sampling.Sampler.from_yaml(config)
        data = f3dasm.ExperimentData.from_sampling(sampler)

        domain = f3dasm.Domain.from_yaml(config.design)
        bounds = np.array(
            [(parameter.lower_bound, parameter.upper_bound)
             for parameter in domain.get_continuous_input_parameters().values()]
        )
        _, saltelli_sequence = mfb.sampling.generate_qr_ssadoe(
            N=config.sampler.number_of_samples,
            D=len(bounds),
            seed=config.sampler.seed
        )
        continuous_input_values = saltelli_sequence * \
            (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]
        categorical_input_values = np.tile(
            data.get_input_data().values[:, len(
                bounds):][0], (len(saltelli_sequence), 1)
        )

        input_values = np.hstack(
            (continuous_input_values,
             categorical_input_values)
        )
        data.add_numpy_arrays(input=input_values)

        data.data.data = data.data.data[config.sampler.number_of_samples:].reset_index(
            drop=True)

        # # Save input data
        # input_data = data.get_input_data()
        # input_data.to_csv('input_seed%d.csv' % config.sampler.seed)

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


if __name__ == "__main__":
    if os.path.exists('/home/leoguo/GitHub/CELLCOMP/OptComp/0'):
        shutil.rmtree('/home/leoguo/GitHub/CELLCOMP/OptComp/0')
    main()
