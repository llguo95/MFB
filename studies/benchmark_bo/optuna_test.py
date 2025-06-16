import optuna


def objective(trial):
    # x = trial.suggest_float('x', -10, 10)
    x = trial.suggest_int('x', -10, 10)
    return (x - 2) ** 2


study = optuna.create_study()
study.optimize(objective, n_trials=100)

study
