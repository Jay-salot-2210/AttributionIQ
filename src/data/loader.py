import pandas as pd
import numpy as np

def laod_and_split_criteo(filepath:str, train_ratio:float = 0.7, val_ratio: float = 0.15):
    print(f"Loading raw data from {filepath}...")
    df = pd.read_csv(filepath, sep='\t')

    # Binary indicator for deepsurv model 
    df['is_censored'] = (df['conversion_timestamp'] == -1).astype(int)

    # Sort strictly by timestamp to ensure time based split
    df = df.sort_values(by='timestamp')

    n_total = len(df)
    train_idx = int(n_total * train_ratio)
    val_idx = int(n_total*(train_ratio + val_ratio))

    train_df = df.iloc[:train_idx].copy()
    val_df = df.iloc[train_idx:val_idx].copy()
    test_df = df.iloc[val_idx].copy()

    print(f"Split complete. Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    return train_df, val_df , test_df