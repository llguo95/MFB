import pandas as pd
import numpy as np

df = pd.read_csv(
    "/home/leoguo/GitHub/MFB/studies/spinodal/spinodal_doe_data.csv",
    header=[0, 1], index_col=0
)

Objective = np.sqrt(
    np.square(df.output.EA / df.output.EA.mean()) +
    np.square(df.output.Peak_Force.mean() / df.output.Peak_Force)
)

# print(Objective)

df[('output', 'Objective')] = Objective

print(df)

# res = np.vstack((30 * np.ones((40, 1)), 45 * np.ones((10, 1))))

# for i in range(len(df)):
#     if i < 40:
#         df.at[i, ('input', 'res')] = 30
#     else:
#         df.at[i, ('input', 'res')] = 45

# df.to_csv("/home/leoguo/GitHub/MFB/studies/spinodal/spinodal_doe_data.csv")
