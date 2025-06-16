import pandas as pd

df = pd.read_csv(
    "/home/leoguo/GitHub/MFB/studies/wirebond/opt/initial_doe_mfbo_old.csv",
    header=[0, 1],
    index_col=0,
)

WThk = 0.39 * df.input.Wire_Thickness.values + 0.1
FL = 0.7 * df.input.Foot_Length.values + 0.5
MeshSize_XY = 2 - 0.9 * df.input.MeshSize_XY.values

df_new = pd.DataFrame(
    columns=df.columns,
    data={
        ('input', 'Wire_Thickness'): WThk,
        ('input', 'Foot_Length'): FL,
        ('input', 'MeshSize_XY'): MeshSize_XY,
        ('output', 'max_AEPS'): df.output.max_AEPS.values
    }
)

# df_new.to_csv(
#     "/home/leoguo/GitHub/MFB/studies/wirebond/opt/initial_doe_mfbo.csv")
