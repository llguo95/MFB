# from typing import Any
import torch
# import f3dasm
# import numpy as np
# import mfb
# import autograd.numpy as np


# def minimize(
#     fun_torch: f3dasm.Function,
#     x_torch: torch.Tensor,
#     optimizer_class: torch.optim.Optimizer,
#     optimizer_hyperparameter: dict,
#     n_iter: int,
# ):
#     x_torch.requires_grad_()

#     optimizer = optimizer_class(
#         params=[x_torch],
#         **optimizer_hyperparameter,
#     )

#     for _ in range(n_iter):
#         optimizer.zero_grad()
#         loss = fun_torch(x_torch).requires_grad_()
#         loss.backward()
#         optimizer.step()

#         print([x_torch, loss])

#     return x_torch, loss


# def fun_torch(x_torch):
#     # with torch.no_grad():
#     #     y_numpy = fun_numpy(x_torch.cpu().numpy())

#     # y_torch = torch.from_numpy(y_numpy)

#     y_torch = fun_numpy(x_torch)

#     return y_torch


# dim = 1
# fun_numpy = mfb.functions.pybenchfunction.AlpineN2(
#     # fun = f3dasm.datageneration.Ackley(
#     dimensionality=dim,
#     scale_bounds=np.tile([0.0, 1.0], (dim, 1)),
#     offset=False,
# )


# x_torch = torch.tensor([0.5])
# optimizer_class = torch.optim.Adam
# optimizer_hyperparameter = dict(lr=0.01)
# n_iter = 5
# x_torch, loss = minimize(
#     fun_torch=fun_torch, x_torch=x_torch, optimizer_class=optimizer_class, optimizer_hyperparameter=optimizer_hyperparameter, n_iter=n_iter)


def eggholder_function(x):
    return -(x[1] + 47) * torch.sin(torch.sqrt(torch.abs(x[1] + x[0]/2 + 47))) - x[0]*torch.sin(torch.sqrt(torch.abs(x[0]-(x[1]+47))))


def minimize(function, initial_parameters):
    list_params = []
    params = initial_parameters
    params.requires_grad_()
    optimizer = torch.optim.Adam([params], lr=0.1)

    for i in range(5):
        optimizer.zero_grad()
        loss = function(params)
        loss.backward()
        optimizer.step()
        list_params.append(params.detach().clone())  # here

        print(params, loss.item())

    return params, list_params


starting_point = torch.tensor([-30., -10.])
minimized_params, list_of_params = minimize(eggholder_function, starting_point)
