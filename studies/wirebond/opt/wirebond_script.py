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


def wirebond_function(design: f3dasm.Design, hyperparameters: dict):

    df = pd.read_csv(
        "/home/leoguo/GitHub/MFB/studies/wirebond/opt/initial_doe_mfbo.csv",
        header=[0, 1], index_col=0
    )

    regressor_name = design.get('regressor_name')
    acquisition_name = design.get('acquisition_name')
    kernel_name = design.get('kernel_name')

    result = wirebond_opt(
        initial_doe=df,
        regressor_name=regressor_name,
        acquisition_name=acquisition_name,
        kernel_name=kernel_name,
        jobnumber=design.job_number,
        hyperparameters=hyperparameters
    )

    design.set('WThk_rec', result[1].flatten()[0])
    design.set('FL_rec', result[1].flatten()[1])
    design.set('max_AEPS_rec', result[2])

    return design


def wirebond_opt(
        initial_doe,
        regressor_name,
        acquisition_name,
        kernel_name,
        jobnumber,
        hyperparameters: dict,
):
    dimensionality = 2
    lf_cost = hyperparameters.optimization.lf_cost
    seed = hyperparameters.seed

    number_of_samples = int(4 ** dimensionality)

    if regressor_name == "Sogpr":
        budget = None
    else:
        budget = hyperparameters.optimization.budget

    MeshSize_XYs = [hyperparameters.MeshSize_XY_lf,
                    hyperparameters.MeshSize_XY_hf]
    costs = [lf_cost, 1.]

    bounds = np.tile([0.0, 1.0], (dimensionality, 1))
    domain = f3dasm.make_nd_continuous_domain(
        bounds=bounds, dimensionality=dimensionality)

    # kernel = gpytorch.kernels.ScaleKernel(
    #     getattr(gpytorch.kernels, hyperparameters.regression.kernel_name)())

    kernel = gpytorch.kernels.ScaleKernel(
        getattr(gpytorch.kernels, kernel_name)())

    mean = getattr(gpytorch.means, hyperparameters.regression.mean_name)()

    if regressor_name == "Sogpr":
        optimizer_name = "BayesianOptimizationTorch"
    else:
        optimizer_name = "MFBayesianOptimizationTorch"

    regressor_class = getattr(mfb.machinelearning.gpr, regressor_name)

    regressor_parameters_class = getattr(
        mfb.machinelearning.gpr, regressor_name + '_Parameters')

    regressor_parameters = regressor_parameters_class(
        kernel=kernel,
        mean=mean,
        noise_fix=False,  # not config.aug_type == 'noise',
        training_iter=150,
        verbose_training=False,
        opt_algo_kwargs=dict(lr=0.1)
    )

    if regressor_name == 'Sogpr':
        iterations = hyperparameters.optimization.budget
    else:
        iterations = hyperparameters.optimization.iterations

    fidelity_functions = []

    for MeshSize_XY in MeshSize_XYs:

        # MeshSize_XY = 2 - 0.9 * aug_coefficient

        fidelity_function = WirebondFunction(
            seed=seed,
            MeshSize_XY=MeshSize_XY,
            jobnumber=jobnumber
        )

        fidelity_functions.append(fidelity_function)

    multifidelity_function = mfb.functions.MultiFidelityFunction(
        fidelity_functions=fidelity_functions,
        fidelity_parameters=MeshSize_XYs,
        costs=costs,
    )

    if regressor_name == "Sogpr":
        objective_function = WirebondFunction(
            seed=seed,
            MeshSize_XY=MeshSize_XYs[-1],
            jobnumber=jobnumber
        )
    else:
        objective_function = multifidelity_function

    acquisition_class = getattr(
        mfb.machinelearning.acquisition_functions, acquisition_name)

    optimizer_parameters_class = getattr(
        mfb.optimization, optimizer_name + '_Parameters')
    optimizer_parameters = optimizer_parameters_class(
        regressor=regressor_class,
        regressor_hyperparameters=regressor_parameters,
        acquisition=acquisition_class,
        acquisition_hyperparameters=mfb.optimization.Acquisition_Parameters(),
        n_init=number_of_samples,
        visualize_gp=False,
    )

    optimizer_parameters.regressor_hyperparameters_sogpr = mfb.machinelearning.gpr.Sogpr_Parameters()

    optimizer_class: f3dasm.Optimizer = getattr(
        mfb.optimization, optimizer_name)
    optimizer = optimizer_class(
        data=f3dasm.ExperimentData(design=domain), seed=seed)
    optimizer.parameter = optimizer_parameters

    if regressor_name == 'Sogpr':
        samples = f3dasm.ExperimentData(design=domain)

        input_arr = initial_doe.input[
            initial_doe.input.MeshSize_XY == MeshSize_XYs[-1]].drop("MeshSize_XY", axis=1).values

        # Scale the input data
        lower, upper = objective_function.scale_bounds.T
        input_arr = (input_arr - lower) / (upper - lower)

        output_arr = initial_doe.output[
            initial_doe.input.MeshSize_XY == MeshSize_XYs[-1]].max_AEPS.values[:, None]

        samples.add_numpy_arrays(input_arr, output_arr)

    else:
        samples = []

        for MeshSize_XY in MeshSize_XYs:
            samples_fidelity = f3dasm.ExperimentData(design=domain)

            input_arr = initial_doe.input[
                initial_doe.input.MeshSize_XY == MeshSize_XY].drop("MeshSize_XY", axis=1).values

            # Scale the input data
            lower, upper = objective_function.fidelity_functions[0].scale_bounds.T
            input_arr = (input_arr - lower) / (upper - lower)

            output_arr = initial_doe.output[
                initial_doe.input.MeshSize_XY == MeshSize_XY].max_AEPS.values[:, None]

            samples_fidelity.add_numpy_arrays(input_arr, output_arr)
            samples.append(samples_fidelity)

    result = mfb.run_optimization_with_doe(
        optimizer=optimizer,
        function=objective_function,
        iterations=iterations,
        samples=samples,
        budget=budget,
    )

    return result


class WirebondFunction(f3dasm.Function):
    def __init__(self, seed=None, MeshSize_XY: float = None, jobnumber: int = 0, iteration_number: int = 0,):
        super().__init__(seed)
        self.MeshSize_XY = MeshSize_XY
        self.jobnumber = jobnumber
        self.iteration_number = iteration_number
        self.scale_bounds = np.array([
            [0.1, 0.49],
            [0.5, 1.2],
        ])

    def __call__(self, input_x: f3dasm.ExperimentData) -> np.ndarray:
        # output = wirebond_objective(
        #     X=input_x, MeshSize_XY=self.MeshSize_XY, jobnumber=self.jobnumber, iteration_number=self.iteration_number
        # )

        WThk, FL = input_x.flatten()

        work_folder_name = 'job_%d' % self.jobnumber
        # out_path = work_folder_name + '/Max_Strain_WThk=' + str(WThk) \
        #     + '_FL=' + str(FL) \
        #     + '_MeshSizeXY=' + str(MeshSize_XY) + '.txt'

        geometric_inputs = work_folder_name + '/01_Geometric_Inputs.txt'
        mesh_parameters = work_folder_name + '/02_Mesh_Parameters.txt'
        postprocessing = work_folder_name + '/21_Postprocessing.txt'

        if not os.path.exists(work_folder_name):
            # os.mkdir(work_folder_name)
            shutil.copytree(
                "/home/leoguo/GitHub/MFB/studies/wirebond/resources",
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
                print('MeshSize_XY = ' + str(self.MeshSize_XY), end='\n')
            else:
                print(line, end='')

        post_processing_file = fileinput.FileInput(
            files=postprocessing, inplace=True)
        for line in post_processing_file:
            if "*CFOPEN,Max_Strain_id" in line:  # Job output identifier
                print('*CFOPEN,Max_Strain_id_%d,txt' %
                      self.iteration_number, end='\n')
            else:
                print(line, end='')

        cmdl = \
            '"ansys2019r3" -p ansys -dis -mpi INTELMPI -np 6 -lch -dir "' \
            + work_folder_name + '" -j "wirebond_ms_' \
            + str(self.MeshSize_XY) + '" -s read -l en-us -b -i "' + \
            work_folder_name + '/01_Geometric_Inputs.txt"'

        start = time.time()
        if socket.gethostname() == 'hp':
            time.sleep(0.05)
        else:
            os.system(cmdl)
        end = time.time()

        logging.info('Mesh size = %.2f, time elapsed = %.2f' %
                     (self.MeshSize_XY, end - start))

        out_path = work_folder_name + '/Max_Strain_id_%d' % self.iteration_number + '.txt'
        if os.path.exists(out_path):
            out_content = open(out_path, 'rb').read()
            resi = np.array(float(out_content))
        else:
            resi = None

        return np.array([resi])[:, None]
