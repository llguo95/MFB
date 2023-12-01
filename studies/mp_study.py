import multiprocessing as mp
import time
import numpy as np


def eval_obj_at_inp(obj, inp):
    return obj(inp)


def objective(x):
    expensive_result = np.sum(x)
    time.sleep(.25)
    return expensive_result


def execute_parallel(input_data):
    with mp.Pool() as pool:
        expensive_result_column = pool.starmap(
            eval_obj_at_inp, [
                (objective, input_row) for input_row in input_data
            ]
        )
    return expensive_result_column


def execute_sequential(input_data):
    expensive_result_column = [objective(input_row)
                               for input_row in input_data]
    return expensive_result_column


number_of_tasks = 2
dimensionality = 1
input_data = np.random.rand(number_of_tasks, dimensionality)

start = time.time()
execute_parallel(input_data=input_data)
end = time.time()
time_parallel = end - start

start2 = time.time()
execute_sequential(input_data=input_data)
end2 = time.time()
time_sequential = end2 - start2

print(
    f"Executed parallel program in {time_parallel:.5f} seconds"
)

print(
    f"Executed sequential program in {time_sequential:.5f} seconds"
)
