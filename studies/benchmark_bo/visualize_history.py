import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

history_path = "/home/leoguo/GitHub/MFB/studies/benchmark_bo/postprocess_v3/combined_experiment/history_61.csv"
history_df = pd.read_csv(history_path, header=[0, 1], index_col=0)
history_cmin = np.minimum.accumulate(history_df.output.y)

# plt.figure()
# plt.plot(history_cmin)

plt.figure()
plt.imshow(history_df.input.values.T, aspect=20)
plt.colorbar()

plt.show()
