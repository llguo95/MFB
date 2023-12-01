import mfb
import gpytorch
import f3dasm
import numpy as np
import pandas as pd
import os
import socket
import shutil
import fileinput
import time
import logging


def wirebond_function_4D_constrain(design: f3dasm.Design):
    Wire_Thickness = design.get('Wire_Thickness')
    Foot_Length = design.get('Foot_Length')
    Loop_Height = design.get('Loop_Height')
    Loop_Length = design.get('Loop_Length')
    MeshSize_XY = float(design.get('MeshSize_XY'))

    max_AEPS = wirebond_objective_4D_constrain(
        Wire_Thickness,
        Foot_Length,
        Loop_Height,
        Loop_Length,
        MeshSize_XY,
        jobnumber=design.job_number
    )

    design.set('max_AEPS', max_AEPS)

    return design


def wirebond_function_5D(design: f3dasm.Design):
    Wire_Thickness = design.get('Wire_Thickness')
    Foot_Length = design.get('Foot_Length')
    Loop_Height_1 = design.get('Loop_Height_1')
    Loop_Height_2 = design.get('Loop_Height_2')
    Loop_Height_3 = design.get('Loop_Height_3')
    MeshSize_XY = float(design.get('MeshSize_XY'))

    max_AEPS = wirebond_objective_5D(
        Wire_Thickness,
        Foot_Length,
        Loop_Height_1,
        Loop_Height_2,
        Loop_Height_3,
        MeshSize_XY,
        jobnumber=design.job_number
    )

    design.set('max_AEPS', max_AEPS)

    return design


def wirebond_objective_4D_constrain(
        Wire_Thickness,
        Foot_Length,
        Loop_Height,
        Loop_Length,
        MeshSize_XY,
        jobnumber,
):

    work_folder_name = 'job_%d' % jobnumber

    geometric_inputs = work_folder_name + '/01_Geometric_Inputs.txt'
    mesh_parameters = work_folder_name + '/02_Mesh_Parameters.txt'
    postprocessing = work_folder_name + '/21_Postprocessing.txt'

    if not os.path.exists(work_folder_name):
        shutil.copytree(
            "/home/leoguo/GitHub/MFB/studies/wirebond/resources",
            work_folder_name
        )

    geometric_inputs_file = fileinput.FileInput(
        files=geometric_inputs, inplace=True)
    for line in geometric_inputs_file:
        if "WThk = " in line:  # Wire thickness
            print('WThk = ' + str(Wire_Thickness), end='\n')
        elif "FL = " in line:  # Foot length
            print('FL = ' + str(Foot_Length), end='\n')
        elif "L_H1 = " in line:  # Loop height
            print('L_H1 = ' + str(Loop_Height), end='\n')
        elif "L_H2 = " in line:
            print('L_H2 = ' + str(Loop_Height), end='\n')
        elif "L_H3 = " in line:
            print('L_H3 = ' + str(Loop_Height), end='\n')
        elif "L_L2 = " in line:  # Loop length
            print('L_L2 = ' + str(Loop_Length), end='\n')
        elif "L_L3 = " in line:
            print('L_L3 = ' + str(Loop_Length), end='\n')
        else:
            print(line, end='')

    mesh_parameters_file = fileinput.FileInput(
        files=mesh_parameters, inplace=True)
    for line in mesh_parameters_file:
        if "MeshSize_XY = " in line:  # XY-plane mesh size
            print('MeshSize_XY = ' + str(MeshSize_XY), end='\n')
        else:
            print(line, end='')

    post_processing_file = fileinput.FileInput(
        files=postprocessing, inplace=True)
    for line in post_processing_file:
        if "*CFOPEN,Max_Strain_id" in line:  # Job output identifier
            print('*CFOPEN,Max_Strain_id_%d,txt' %
                  jobnumber, end='\n')
        else:
            print(line, end='')

    cmdl = \
        '"ansys2019r3" -p ansys -dis -mpi INTELMPI -np 6 -lch -dir "' \
        + work_folder_name + '" -j "wirebond_ms_' \
        + str(MeshSize_XY) + '" -s read -l en-us -b -i "' + \
        work_folder_name + '/01_Geometric_Inputs.txt"'

    start = time.time()
    if socket.gethostname() == 'hp':
        time.sleep(0.05)
    else:
        os.system(cmdl)
    end = time.time()

    logging.info('Mesh size = %.2f, time elapsed = %.2f' %
                 (MeshSize_XY, end - start))

    out_path = work_folder_name + '/Max_Strain_id_%d' % jobnumber + '.txt'
    if os.path.exists(out_path):
        out_content = open(out_path, 'rb').read()
        resi = np.array(float(out_content))
        shutil.rmtree(work_folder_name)
    else:
        resi = None

    return np.array([resi])[:, None]


def wirebond_objective_5D(
        Wire_Thickness,
        Foot_Length,
        Loop_Height_1,
        Loop_Height_2,
        Loop_Height_3,
        MeshSize_XY,
        jobnumber,
):

    work_folder_name = 'job_%d' % jobnumber

    geometric_inputs = work_folder_name + '/01_Geometric_Inputs.txt'
    mesh_parameters = work_folder_name + '/02_Mesh_Parameters.txt'
    postprocessing = work_folder_name + '/21_Postprocessing.txt'

    if not os.path.exists(work_folder_name):
        shutil.copytree(
            "/home/leoguo/GitHub/MFB/studies/wirebond/resources",
            work_folder_name
        )

    geometric_inputs_file = fileinput.FileInput(
        files=geometric_inputs, inplace=True)
    for line in geometric_inputs_file:
        if "WThk = " in line:  # Wire thickness
            print('WThk = ' + str(Wire_Thickness), end='\n')
        elif "FL = " in line:  # Foot length
            print('FL = ' + str(Foot_Length), end='\n')
        elif "L_H1 = " in line:  # Loop height
            print('L_H1 = ' + str(Loop_Height_1), end='\n')
        elif "L_H2 = " in line:
            print('L_H2 = ' + str(Loop_Height_2), end='\n')
        elif "L_H3 = " in line:
            print('L_H3 = ' + str(Loop_Height_3), end='\n')
        else:
            print(line, end='')

    mesh_parameters_file = fileinput.FileInput(
        files=mesh_parameters, inplace=True)
    for line in mesh_parameters_file:
        if "MeshSize_XY = " in line:  # XY-plane mesh size
            print('MeshSize_XY = ' + str(MeshSize_XY), end='\n')
        else:
            print(line, end='')

    post_processing_file = fileinput.FileInput(
        files=postprocessing, inplace=True)
    for line in post_processing_file:
        if "*CFOPEN,Max_Strain_id" in line:  # Job output identifier
            print('*CFOPEN,Max_Strain_id_%d,txt' %
                  jobnumber, end='\n')
        else:
            print(line, end='')

    cmdl = \
        '"ansys2019r3" -p ansys -dis -mpi INTELMPI -np 6 -lch -dir "' \
        + work_folder_name + '" -j "wirebond_ms_' \
        + str(MeshSize_XY) + '" -s read -l en-us -b -i "' + \
        work_folder_name + '/01_Geometric_Inputs.txt"'

    start = time.time()
    if socket.gethostname() == 'hp':
        time.sleep(0.05)
    else:
        os.system(cmdl)
    end = time.time()

    logging.info('Mesh size = %.2f, time elapsed = %.2f' %
                 (MeshSize_XY, end - start))

    out_path = work_folder_name + '/Max_Strain_id_%d' % jobnumber + '.txt'
    if os.path.exists(out_path):
        out_content = open(out_path, 'rb').read()
        resi = np.array(float(out_content))
        shutil.rmtree(work_folder_name)
    else:
        resi = None

    return np.array([resi])[:, None]
