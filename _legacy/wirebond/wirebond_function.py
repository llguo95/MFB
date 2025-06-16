"""Wirebond function
"""

import f3dasm
import numpy as np
import os
import pandas as pd
import shutil
import fileinput
from typing import Any

import logging
import time


class Wirebond_function(f3dasm.Function):

    def __init__(
        self,
        dimensionality: int = 2,
        seed: Any or int = None,
        aug_coefficient: float = None,
        jobnumber: int = 0,
    ):
        super().__init__(seed)

        self.dimensionality = dimensionality
        self.aug_coefficient = aug_coefficient

        self.scale_bounds = np.tile([0.0, 1.0], (self.dimensionality, 1))
        self.jobnumber = jobnumber

    def evaluate_single(self, xi: np.ndarray):

        history_file = 'history_%d.csv' % self.jobnumber

        WThk = np.round(0.39 * xi[0] + 0.1, 6)
        FL = np.round(0.7 * xi[1] + 0.5, 6)

        MeshSize_XY = np.round(2 - 0.9 * self.aug_coefficient, 6)

        if not os.path.exists(history_file):
            df = pd.DataFrame(columns=['WThk', 'FL', 'MeshSize_XY', 'MaxEPS'])
            df.to_csv(history_file, index=False)

        df = pd.read_csv(history_file)
        df_update = pd.DataFrame([[WThk, FL, MeshSize_XY, np.nan]], columns=[
                                 'WThk', 'FL', 'MeshSize_XY', 'MaxEPS'])
        df = pd.concat([df, df_update])
        df.to_csv(history_file, index=False)

        work_folder_name = 'wirebond_multifidelity_%d' % self.jobnumber
        out_path = work_folder_name + '/Max_Strain_WThk=' + str(WThk) \
            + '_FL=' + str(FL) \
            + '_MeshSizeXY=' + str(MeshSize_XY) + '.txt'

        geometric_inputs = work_folder_name + '/01_Geometric_Inputs.txt'
        mesh_parameters = work_folder_name + '/02_Mesh_Parameters.txt'

        if not os.path.exists(work_folder_name):
            # os.mkdir(work_folder_name)
            shutil.copytree(
                "/home/leoguo/MFB/studies/wirebond/\
                    resources/wirebond_multifidelity_source",
                # "/home/leoguo/Documents/GitHub/MFB/studies/wirebond/resources/wirebond_multifidelity_source",
                # "/home/leoguo/Documents/GitHub/F3DASM/src/f3dasm/examples/wirebond/resources/wirebond_multifidelity_source",
                # "/home/leoguo/wirebondBO/F3DASM/src/f3dasm/examples/wirebond/resources/wirebond_multifidelity_source",
                work_folder_name
            )

        geometric_inputs_file = fileinput.FileInput(
            files=geometric_inputs, inplace=True)
        for line in geometric_inputs_file:
            if "WThk = " in line:  # Wire thickness
                print('WThk = ' + str(WThk), end='\n')
            elif "FL = " in line:  # Foot length
                print('FL = ' + str(FL), end='\n')
            else:
                print(line, end='')

        mesh_parameters_file = fileinput.FileInput(
            files=mesh_parameters, inplace=True)
        for line in mesh_parameters_file:
            if "MeshSize_XY = " in line:  # XY-plane mesh size
                print('MeshSize_XY = ' + str(MeshSize_XY), end='\n')
            else:
                print(line, end='')

        # cmdl = \
        #     '"ansys2019r3" -p ansys -dis -mpi INTELMPI -np 2 -lch -dir "' \
        #     + work_folder_name + '" -j "wirebond_ms_' \
        #     + str(MeshSize_XY) + '" -s read -l en-us -b -i "' + \
        #     work_folder_name + '/01_Geometric_Inputs.txt"'
        start = time.time()
        # os.system(cmdl)
        time.sleep(0.05)
        end = time.time()
        logging.info('Mesh size = %.2f, time elapsed = %.2f' %
                     (MeshSize_XY, end - start))
        if os.path.exists(out_path):
            out_content = open(out_path, 'rb').read()
            resi = np.array(float(out_content))
        else:
            resi = np.random.rand()
            # resi = 0. # np.nan
            # f = open(out_path, "w")
            # f.write(str(resi))

            # raise 'nan value'

        os.system('rm -r %s' % work_folder_name)

        return resi, df

    def evaluate(self, x: np.ndarray):

        res = []
        history_file = 'history_%d.csv' % self.jobnumber

        for xi in x[None, :]:

            resi, df = self.evaluate_single(xi=xi)

            while resi is np.nan:
                xi = np.random.rand(2)
                resi = self.evaluate_single(xi=xi)

            df.iloc[-1]['MaxEPS'] = resi
            df.to_csv(history_file, index=False)

            res.append(resi)

        return np.array(res).reshape(-1, 1)
