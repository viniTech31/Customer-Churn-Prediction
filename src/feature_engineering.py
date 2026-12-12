import pandas as pd
import numpy as np


def create_features(df):

    df = df.copy()

    # 1. Average Spend per Month
    df["Average_Spend"] = df["Total Spend"] / (df["Tenure"] + 1)

    # 2. Usage per Month
    df["Usage_Per_Tenure"] = df["Usage Frequency"] / (df["Tenure"] + 1)

    # 3. Support Call Ratio
    df["Support_Call_Ratio"] = df["Support Calls"] / (df["Tenure"] + 1)

    # 4. Customer Inactivity
    df["Customer_Inactivity"] = np.where(
        df["Last Interaction"] > 15, 1, 0
    )

    return df