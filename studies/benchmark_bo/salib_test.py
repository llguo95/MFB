from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
from SALib.test_functions import Ishigami

problem = {
    # 'groups': ['Group_1', 'Group_2', 'Group_2'],
    'names': ['x1', 'x2', 'x3'],
    'num_vars': 3,
    'bounds': [[0, 1]] * 3
}

param_values = sobol_sample.sample(problem, 2, calc_second_order=False)
Y = Ishigami.evaluate(param_values)
Si = sobol_analyze.analyze(problem, Y, print_to_console=True)
