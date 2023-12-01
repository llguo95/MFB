import logging
from time import sleep
import autograd.numpy as np
import hydra
from hydra.core.config_store import ConfigStore
import f3dasm
from config import Config

import mfb


def initial_script(config: Config):

    ################################
    # Create design of experiments #
    ################################

    design = f3dasm.DesignSpace.from_yaml(yaml=config.design)

    sampler_class: f3dasm.Sampler = f3dasm.find_class(
        mfb.sampling, config.hyperparameters.sampler_name)
    sampler = sampler_class(design=design, seed=config.hyperparameters.seed)

    data = f3dasm.ExperimentData(design=design)
    data_space = sampler.get_samples(
        numsamples=config.hyperparameters.number_of_samples)

    for augmentation_i in config.hyperparameters.aug_coeffs:
        data_space.data[('input', 'aug_coeff')] = [
            augmentation_i] * len(data_space.data)
        data.add(data_space.data)

    data.data = data.data.reset_index(drop=True)

    data.data.sort_index(axis=1, level=[0, 1], ascending=[
                         True, False], inplace=True)

    # Store the experimentdata to a csv file
    data.store(config.name)

    # # Create the JobQueue object
    job_queue = f3dasm.experiment.JobQueue(
        filename=config.hpc.jobqueue_filename)

    job_queue.create_jobs_from_experimentdata(data)

    ##

    # Write the JobQueue object to a file
    job_queue.write_new_jobfile()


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
        job(config)

    else:
        sleep(3*config.hpc.jobid)  # Just to asynchronize the jobs
        job(config)


def job(config: Config):

    # Retrieve the queue
    job_queue = f3dasm.experiment.JobQueue(
        filename=config.hpc.jobqueue_filename)

    data: f3dasm.ExperimentData = f3dasm.ExperimentData.from_csv(
        filename=config.name)

    while True:
        try:
            jobnumber = job_queue.get()
        except f3dasm.experiment.NoOpenJobsError:
            break

        args = data.get_inputdata_by_index(jobnumber)

        # try:
        max_aeps = execute(jobnumber=jobnumber, **args)
        job_queue.mark_finished(jobnumber)

        # except Exception as e:
        #     log.error(e)
        #     job_queue.mark_error(jobnumber)

        data.write_outputdata_by_index(
            filename=config.name, index=jobnumber, value=max_aeps)


def execute(
        jobnumber,
        Foot_Length,
        Wire_Thickness,
        aug_coeff,
):

    wirebond_fun = mfb.functions.Wirebond_function(
        aug_coefficient=aug_coeff, jobnumber=jobnumber)
    max_AEPS = wirebond_fun.evaluate(x=np.array([Foot_Length, Wire_Thickness]))

    return max_AEPS


cs = ConfigStore.instance()
cs.store(name="f3dasm_config", node=Config)

log = logging.getLogger(__name__)

if __name__ == "__main__":
    main()
