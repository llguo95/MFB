import f3dasm
import fileinput
import logging
import numpy as np
import os
from pathlib import Path
import scipy.io as sio
import shutil
import socket
import time


def spinodal_function(design: f3dasm.Design, pbs_jobid):
    Ro = design.get('Ro')
    res = float(design.get('res'))
    time_step = float(design.get('time_step'))
    time_max = float(design.get('time_max'))
    scale_factor = float(design.get('scale_factor'))
    Theta_1 = design.get('Theta_1')
    Theta_2 = design.get('Theta_2')
    Theta_3 = design.get('Theta_3')

    X = np.array(
        [Ro, res, Theta_1, Theta_2, Theta_3]
    )

    (Mass, EA, Peak_Force, CE, combined), simulation_time = spinodal_objective(
        X=X,
        time_step=time_step,
        time_max=time_max,
        scale_factor=scale_factor,
        jobnumber=design.job_number,
        pbs_jobid=pbs_jobid,
    )
    design.set('Mass', Mass)
    design.set('EA', EA)
    design.set('Peak_Force', Peak_Force)
    design.set('CE', CE)
    design.set('combined', combined)
    design.set('simulation_time', simulation_time)

    return design


def spinodal_objective(
        X,
        time_step=0.001,
        time_max=0.1,
        scale_factor=1.,
        jobnumber=0,
        iteration_number=0,
        pbs_jobid=0,
        return_wd=False,
):
    logging.info(
        "job %d X (unscaled) at spinodal_objective %s" % (jobnumber, str(X))
    )

    # Path to OptComp (https://github.com/MCM-QMUL/CELLCOMP). Change locally if needed.
    OptComp_directory = Path(__file__).parents[4] / 'CELLCOMP/OptComp'

    # Path to resources directory to be copied.
    resources_directory = OptComp_directory + "/spinodal_resources"

    # Path to working directory to be created.
    work_directory = OptComp_directory + "/%s/job_%d/iteration_%d" % (
        pbs_jobid, jobnumber, iteration_number
    )

    # Create working directory if it does not already exist.
    if not os.path.isdir(work_directory):
        shutil.copytree(src=resources_directory, dst=work_directory)

    # Path to SETTING.inp.
    SETTING_input_path = work_directory + "/SETTING.inp"

    # Setting time step and max. simulation time
    SETTING_input_file = fileinput.FileInput(
        files=SETTING_input_path, inplace=True
    )
    for line in SETTING_input_file:
        print(line.replace(', 0.001,, 0.1', ', %f,, %f' %
              (time_step, time_max)), end='')

    # Setting mass scale factor
    SETTING_input_file = fileinput.FileInput(
        files=SETTING_input_path, inplace=True
    )
    for line in SETTING_input_file:
        print(line.replace('*Dynamic, Explicit',
              '*Dynamic, Explicit, scale factor=%f' % scale_factor), end='')

    # Path to (identifiable) temporary directory in GIBBON for mesh information.
    temp_directory = OptComp_directory + "/GIBBON/data/temp_%s_job_%d_iter_%d" % (
        pbs_jobid, jobnumber, iteration_number
    )

    # Create temporary directory if it does not already exist.
    if not os.path.isdir(temp_directory):
        os.mkdir(temp_directory)

    # Storing the temporary directory path into a .mat file.
    sio.savemat(work_directory + '/temp_directory.mat',
                {'temp_directory': temp_directory})

    # Paths to input and output .txt files.
    Input_Temp = work_directory + '/aqcusition.txt'
    Output_Temp = work_directory + '/OBJECTIVE_output.txt'

    # Save the input to the input file.
    np.savetxt(Input_Temp, [X.flatten()])

    # The command line to be executed by Python.
    program_path = work_directory + "/Objective_Spinodoid_Tet_Multifidelity"
    cmdl = "matlab -nodisplay -nosplash -nodesktop -r \
            \"try, run('%s'), catch, exit, end, exit\"" % program_path

    # Executing the command line if the script is being run on hpc.
    start = time.time()
    # Please change this name into the name of your local (non-hpc) machine.
    if socket.gethostname() == 'hp':
        np.savetxt(Output_Temp, [np.zeros(5)])
    else:
        os.system(cmdl)
    end = time.time()

    # Calculate the total run time of the simulation.
    simulation_time = end - start

    # Extracting the output value(s).
    if os.path.isfile(Output_Temp):
        Objective = np.loadtxt(Output_Temp)
        logging.info("job %d Objective found: %s" %
                     (jobnumber, str(Objective)))
    else:
        Objective = ['ERROR'] * 5
        logging.error("Objective not found.")

    if return_wd:
        return Objective, simulation_time, work_directory, resources_directory
    else:
        return Objective, simulation_time
