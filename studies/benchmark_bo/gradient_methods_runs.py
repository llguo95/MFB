import mfb
import numpy as np
import scipy.optimize
from scipy.optimize._minimize import MINIMIZE_METHODS, MINIMIZE_SCALAR_METHODS, minimize, minimize_scalar, Bounds
import pandas as pd
import traceback
import os

np.random.seed(0)

data_dimensionality = 5
data_fun_name = 'AlpineN2'

data_fun_class = mfb.functions.find_function(data_fun_name)
data_bounds = np.tile([0.0, 1.0], (data_dimensionality, 1))

data_fun = data_fun_class(
    dimensionality=data_dimensionality,
    scale_bounds=data_bounds,
    offset=False,
    seed=0,
)

data_fun_max_evals = 400 + 64

data_min = data_fun.get_global_minimum(d=data_dimensionality)[1].item()

global_optimizer_name_list = [
    'basinhopping',
    'differential_evolution',
    # 'shgo',
    'dual_annealing',
    # 'direct'
]

# optimizer_name_list = MINIMIZE_METHODS + \
#     MINIMIZE_SCALAR_METHODS + global_optimizer_name_list

optimizer_name_list = MINIMIZE_METHODS + global_optimizer_name_list

# optimizer_name_list = ['nelder-mead', 'powell', 'l-bfgs-b', 'tnc', 'slsqp',]

# optimizer_name_list = ['newton-cg']

# class OptClass(object):
#     def __init__(self, maxiter=10) -> None:
#         self._maxiter = maxiter
#         self._nit = 0

#     def __call__(self, x):
#         if self._nit >= self._maxiter:
#             raise RuntimeError("max iter num")
#         x_frac = x - np.floor(x)
#         y = (data_fun(x_frac) - data_min).item()

#         hist_dict['x'].append(x - np.floor(x))
#         hist_dict['y'].append(y)

#         return y


# data_fun_translated = OptClass()


def data_fun_translated(x):
    x_frac = x - np.floor(x)
    # y = (data_fun(x_frac) - data_min).item()
    y = data_fun(x_frac).item()

    hist_dict['x'].append(x - np.floor(x))
    hist_dict['y'].append(y)

    return y


def jac(x):
    return scipy.optimize.approx_fprime(x, data_fun_translated, 0.01)


for trial in range(10):
    x0 = np.random.rand(data_dimensionality)
    print(x0)

    for method in optimizer_name_list:

        if 'trust' in method or 'dogleg' in method:
            continue

        try:

            hist_dict = {
                'x': [],
                'y': [],
            }

            if method in global_optimizer_name_list:
                minimize_method = getattr(scipy.optimize, method)

                minimize_argument_dict = {
                    'func': data_fun_translated,
                    'x0': x0,
                    'bounds': Bounds(*data_bounds.T),
                    'maxiter': 5,
                    # 'tol': 1.,
                    # 'options': {'disp': True},
                }

                if method in ['basinhopping']:
                    minimize_argument_dict['niter'] = 5
                    del minimize_argument_dict['maxiter']
                    del minimize_argument_dict['bounds']
                if method in ['shgo', 'direct']:
                    del minimize_argument_dict['x0']
            # elif method in MINIMIZE_SCALAR_METHODS:
            #     minimize_method = minimize_scalar

            #     minimize_argument_dict = {
            #         'fun': data_fun_translated,
            #         'method': method,
            #         # 'callback': callback,
            #         'bounds': data_bounds,
            #     }
            elif method in MINIMIZE_METHODS:
                minimize_method = minimize

                minimize_argument_dict = {
                    'fun': data_fun_translated,
                    'jac': jac,
                    'x0': x0,
                    'method': method,
                    'tol': 0.,
                    # 'options': {'disp': True},
                }

                if method in ['nelder-mead', 'powell', 'cobyla',]:
                    del minimize_argument_dict['jac']
                if method in ['newton-cg']:
                    del minimize_argument_dict['tol']

            o = minimize_method(**minimize_argument_dict)

            print()
            # print(o)
            print(method, o.x - np.floor(o.x), o.fun, o.nfev)

            hist_data = np.hstack(
                (np.array(hist_dict['x']),
                    np.array(hist_dict['y'])[:, None])
            )
            columns_tuples = [('input', 'x%d' % i) for i in range(
                data_dimensionality)] + [('output', 'y')]
            columns = pd.MultiIndex.from_tuples(columns_tuples)
            df = pd.DataFrame(data=hist_data, columns=columns)

            data_dir = '/home/leoguo/GitHub/MFB/studies/benchmark_bo/_ots_data/%s_%dD/' % (
                data_fun_name, data_dimensionality)
            if not os.path.exists(path=data_dir):
                os.mkdir(data_dir)

            if len(df) < data_fun_max_evals:
                df_to_conv = pd.concat([df] + [df.iloc[-1:]] *
                                       (data_fun_max_evals - len(df)), ignore_index=True)
            else:
                df_to_conv = df.iloc[:data_fun_max_evals]

            df_to_conv.to_csv('%s/%s_seed%d.csv' % (data_dir, method, trial))

            # print(df)
        except Exception as exception:
            print()
            print('%s optimizer failed: %s' % (method, traceback.format_exc()))
            pass
