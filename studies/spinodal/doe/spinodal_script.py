import autograd.numpy as np
import numpy as np
import os
import f3dasm
import shutil
import socket
import logging
import scipy.io as sio
import fileinput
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

    (Mass, EA, Peak_Force), simulation_time = spinodal_objective(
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
):
    logging.info(
        "job %d X (unscaled) at spinodal_objective %s" % (jobnumber, str(X))
    )

    resources_directory = "/home/leoguo/GitHub/CELLCOMP/OptComp/spinodal_resources"

    work_directory = "/home/leoguo/GitHub/CELLCOMP/OptComp/%s/job_%d/iteration_%d" % (
        pbs_jobid, jobnumber, iteration_number
    )

    if not os.path.isdir(work_directory):
        shutil.copytree(src=resources_directory, dst=work_directory)

    SETTING_input_path = work_directory + "/SETTING.inp"

    SETTING_input_file = fileinput.FileInput(
        files=SETTING_input_path, inplace=True
    )
    for line in SETTING_input_file:
        print(line.replace(', 0.001,, 0.1', ', %f,, %f' %
              (time_step, time_max)), end='')

    SETTING_input_file = fileinput.FileInput(
        files=SETTING_input_path, inplace=True
    )
    for line in SETTING_input_file:
        print(line.replace('*Dynamic, Explicit',
              '*Dynamic, Explicit, scale factor=%f' % scale_factor), end='')

    temp_directory = "/home/leoguo/GitHub/CELLCOMP/OptComp/GIBBON/data/temp_%s_job_%d_iter_%d" % (
        pbs_jobid, jobnumber, iteration_number
    )

    if not os.path.isdir(temp_directory):
        os.mkdir(temp_directory)

    sio.savemat(work_directory + '/temp_directory.mat',
                {'temp_directory': temp_directory})

    Input_Temp = work_directory + '/aqcusition.txt'
    Output_Temp = work_directory + '/OBJECTIVE_output.txt'

    np.savetxt(Input_Temp, [X.flatten()])

    program_path = work_directory + "/Objective_Spinodoid_Tet_Multifidelity"
    cmdl = "matlab -nodisplay -nosplash -nodesktop -r \
            \"try, run('%s'), catch, exit, end, exit\"" % program_path

    start = time.time()
    if socket.gethostname() == 'hp':
        np.savetxt(Output_Temp, [np.zeros(3)])
    else:
        os.system(cmdl)
    end = time.time()
    simulation_time = end - start

    if os.path.isfile(Output_Temp):
        Objective = np.loadtxt(Output_Temp)
        logging.info("Objective found: %s" % str(Objective))
        # os.remove(Input_Temp)
        # os.remove(Output_Temp)
    else:
        logging.error("Objective not found.")
        Objective = ['ERROR'] * 3

    # shutil.rmtree(work_directory)
    # shutil.rmtree(temp_directory)

    return Objective, simulation_time
