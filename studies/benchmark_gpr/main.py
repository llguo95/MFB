import logging
# from typing import List
import autograd.numpy as np
import hydra
# from hydra.core.config_store import ConfigStore
# import pickle

# from matplotlib import pyplot as plt
import f3dasm
from config import Config
# import gpytorch
# import torch
# from sklearn.preprocessing import StandardScaler
# from generate_train_data import *

# from f3dasm.logger import logger
from typing import Callable

import pandas as pd

from time import sleep

from run_regression import execute

import itertools

# from omegaconf import OmegaConf
# OmegaConf.register_new_resolver("eval", eval)


def initial_script(config: Config):

    ##################################
    ## Create design of experiments ##
    ##################################

    design_sf = f3dasm.Domain.from_yaml(yaml=config.design_sf)
    design_mf = f3dasm.Domain.from_yaml(yaml=config.design_mf)

    data = f3dasm.ExperimentData(design=design_mf)

    df_input_sf = pd.DataFrame(
        columns=data.data.data.columns[:-1],
        data=list(itertools.product(
            *[parameter.categories for _, parameter in design_sf.input_space.items()])),
    )

    df_input_mf = pd.DataFrame(
        columns=data.data.data.columns[:-1],
        data=list(itertools.product(
            *[parameter.categories for _, parameter in design_mf.input_space.items()])),
    )

    df_input = pd.concat([df_input_sf, df_input_mf], ignore_index=True)
    df_input[('output', 'r2')] = np.nan

    data.add(data=df_input)

    data.jobs.mark_all_open()

    # data.add_output(output=np.nan, label='r2')

    # Store the experimentdata to a csv file
    data.store(config.name)

    # # Create the JobQueue object
    # job_queue = f3dasm.design._jobqueue._JobQueue(filename=config.hpc.jobqueue_filename)
    # job_queue = f3dasm.design._jobqueue._JobQueue()

    # job_queue.from_data(data.data)

    # Martin Create the JobQueue object

    # job_queue = f3dasm.experiment.JobQueue.from_experimentdata(filename=config.name, experimentdata=data)

    ##

    # Write the JobQueue object to a file
    # job_queue.write_new_jobfile()


@hydra.main(config_path=".", config_name="default")
def main(config: Config):
    """Main script to call

    Parameters
    ----------
    config
        Configuration parameters defined in config.yaml
    """
    # Execute the initial_script for the first job
    if config.hpc.jobid == 0:
        initial_script(config)

    elif config.hpc.jobid == -1:  # Sequential
        initial_script(config)
        job(config, execute)

    else:
        sleep(3*config.hpc.jobid)  # Just to asynchronize the jobs
        job(config, execute)


def job(config: Config, execute_callable: Callable):
    # logger.setLevel(logging.DEBUG)

    # Retrieve the queue
    # job_queue = f3dasm.experiment.JobQueue(filename=config.hpc.jobqueue_filename)

    data: f3dasm.ExperimentData = f3dasm.ExperimentData.from_file(
        filename=config.name)

    # logger.debug('Start job execution')

    data.run(execute_callable, mode='sequential', kwargs={'config': config})
    data.store(config.name)

    # while True:
    #     try:
    #         jobnumber = job_queue.get()
    #     except f3dasm.experiment.NoOpenJobsError:
    #         break

    #     args = data.get_inputdata_by_index(jobnumber)

    #     try:
    #         metrics_df = execute(config, log, **args)
    #         job_queue.mark_finished(jobnumber)

    #     except Exception as e:
    #         log.error(e)
    #         job_queue.mark_error(jobnumber)

    #     data.write_outputdata_by_index(filename=config.name, index=jobnumber, value=metrics_df['2']['R^2_p'])


# cs = ConfigStore.instance()
# cs.store(name="f3dasm_config", node=Config)

log = logging.getLogger(__name__)

if __name__ == "__main__":
    main()

# plt.show()
