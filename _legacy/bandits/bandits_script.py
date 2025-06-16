import f3dasm
import numpy as np
import matplotlib.pyplot as plt


def bandits_function(
    design: f3dasm.Design,
):
    seed = design.get('seed')
    k_arms = design.get('k_arms')
    n_iter = design.get('n_iter')
    eps_greedy = design.get('eps_greedy')
    step_size = design.get('step_size')

    np.random.seed(seed)
    bandit_means = np.random.randn(k_arms)

    Q = np.zeros(k_arms)
    N = np.zeros(k_arms)
    R_tot = 0
    R_mean_list = []
    optimal_action_count = 0
    optimal_action_list = []

    iterations = np.arange(n_iter)
    for i in iterations:
        if np.random.rand() < eps_greedy:
            A = np.random.randint(0, k_arms)
        else:
            A = np.random.choice(np.flatnonzero(Q == Q.max()))

        if A == np.argmax(bandit_means):
            optimal_action_count += 1
        optimal_action_list.append(optimal_action_count / (i + 1))

        R = bandit_means[A] + np.random.randn()

        R_tot += R
        R_mean_list.append(R_tot / (i + 1))

        N[A] += 1
        if step_size is None:
            Q[A] += (R - Q[A]) / N[A]
        else:
            Q[A] += (R - Q[A]) * step_size

    # if visualize_average_reward:
    #     fig, ax = plt.subplots(1, 1, num='average reward')
    #     ax.plot(R_mean_list, label=str(eps_greedy))
    #     ax.plot(np.max(bandit_means) * np.ones(n_iter), 'k--')

    # if visualize_optimal_action:
    #     fig, ax = plt.subplots(1, 1, num='')

    design.set('R_mean_list', R_mean_list)
    design.set('optimal_action_list', optimal_action_list)

    return design  # R_mean_list, optimal_action_list


if __name__ == "__main__":

    for eps_greedy in [0., 0.01, 0.1]:

        design = f3dasm.Design(
            dict_input={
                'seed': 123,
                'k_arms': 10,
                'step_size': None,
                'eps_greedy': eps_greedy,
                'n_iter': 1000,
            },
            dict_output={
                'R_mean_list': np.nan,
                'optimal_action_list': np.nan,
            },
            jobnumber=0
        )

        design = bandits_function(
            design,
        )

        plt.figure(num='mean reward')
        plt.plot(design.output_data['R_mean_list'], label=str(eps_greedy))
        plt.tight_layout()

        plt.figure(num='optimal action')
        plt.plot(
            design.output_data['optimal_action_list'], label=str(eps_greedy))
        plt.tight_layout()


plt.legend()
plt.show()
