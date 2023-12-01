import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import f3dasm

dim = 4
fun = f3dasm.datageneration.Sphere(
    dimensionality=4, offset=False, scale_bounds=np.tile([0.0, 1.0], (dim, 1))
)

theta_1 = np.array([1, 0, .5, 0])
theta_2 = np.array([0, 1, .5, 0])

alpha = np.linspace(0, 1, 25)[:, None]
beta = np.linspace(0, 1, 25)[:, None]

alpha_grid, beta_grid = [np.expand_dims(
    grid, axis=-1) for grid in np.meshgrid(alpha, beta)]

# theta_grid = alpha_grid * \
#     (beta_grid * theta_1 + (1 - beta_grid) * theta_2)
theta_grid = alpha_grid * theta_1 + beta_grid * theta_2

theta_list = theta_grid.reshape(-1, theta_grid.shape[-1])
fun_values = fun(input_x=theta_list)

fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
ax.plot_surface(alpha_grid.squeeze(axis=-1),
                beta_grid.squeeze(axis=-1), fun_values.reshape(alpha_grid.shape[:-1]), cmap=cm.coolwarm)
ax.set_xlabel('alpha')
ax.set_ylabel('beta')
ax.set_zlabel('function value')
ax.set_title('%dD %s function slice' % (dim, fun.name))

plt.show()
