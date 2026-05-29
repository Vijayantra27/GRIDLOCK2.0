import pandas as pd
import numpy as np

train = pd.read_csv("./dataset/train.csv")

def time_to_minutes(timestamp_str):
    hours, minutes = map(int, timestamp_str.split(':'))
    return hours * 60 + minutes

train['minutes'] = train['timestamp'].apply(time_to_minutes)

morning_df = train[train['minutes'] <= 120]
morning_stats = morning_df.groupby(['geohash', 'day'])['demand'].agg(['mean', 'std', 'max']).reset_index()
morning_stats.columns = ['geohash', 'day', 'morning_mean', 'morning_std', 'morning_max']

train_samples = train[(train['day'] == 48) & (train['minutes'] >= 135) & (train['minutes'] <= 825)].copy()
train_samples = pd.merge(train_samples, morning_stats[morning_stats['day'] == 48].drop(columns='day'), on='geohash', how='left')

print("Day 48 - Morning Mean statistics:")
print(train_samples['morning_mean'].describe())
print("\nNumber of zeros or missing in morning_mean:")
print((train_samples['morning_mean'] == 0).sum())
print(train_samples['morning_mean'].isnull().sum())
