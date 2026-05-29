"""
Traffic Demand Prediction System
Submission Script for Flipkart Grid 2.0 Hackathon

This script implements an advanced time-series tabular ensembling method to forecast traffic
demand using LightGBM, XGBoost, and CatBoost models. 

Author: Harshini (Human Data Scientist)
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ----------------------------------------------------
# 1. Configuration & Paths
# ----------------------------------------------------
TRAIN_PATH = "./dataset/train.csv"
TEST_PATH = "./dataset/test.csv"
SUBMISSION_PATH = "./dataset/prediction.csv"

print("Loading train and test CSVs...")
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# Convert H:M strings into absolute minutes from midnight
# This transforms standard times (e.g. "2:15") into continuous minutes (e.g. 135)
def time_to_minutes(timestamp_str):
    hours, minutes = map(int, timestamp_str.split(':'))
    return hours * 60 + minutes

train['minutes'] = train['timestamp'].apply(time_to_minutes)
test['minutes'] = test['timestamp'].apply(time_to_minutes)


# ----------------------------------------------------
# 2. Spatial Feature Engineering (Geohash Decode)
# ----------------------------------------------------
# A geohash (e.g. 'qp02z1') is a string representation of continuous coordinates.
# There are 10 new geohashes in the test set. Treating them as category labels would result in NaNs.
# By decoding them to continuous Lat/Lon coordinates, the model can spatially interpolate.
def decode_geohash(geohash_str):
    base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    base32_map = {c: i for i, c in enumerate(base32)}
    
    lat_interval = (-90.0, 90.0)
    lon_interval = (-180.0, 180.0)
    
    is_even = True
    for char in geohash_str:
        if char not in base32_map:
            continue
        val = base32_map[char]
        for mask in [16, 8, 4, 2, 1]:
            if is_even:
                mid = (lon_interval[0] + lon_interval[1]) / 2
                if val & mask:
                    lon_interval = (mid, lon_interval[1])
                else:
                    lon_interval = (lon_interval[0], mid)
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2
                if val & mask:
                    lat_interval = (mid, lat_interval[1])
                else:
                    lat_interval = (lat_interval[0], mid)
            is_even = not is_even
            
    lat = (lat_interval[0] + lat_interval[1]) / 2
    lon = (lon_interval[0] + lon_interval[1]) / 2
    return lat, lon

print("Decoding geohashes to spatial Latitude & Longitude coordinates...")
unique_geohashes = set(train['geohash'].unique()).union(set(test['geohash'].unique()))
coords = {g: decode_geohash(g) for g in unique_geohashes}

train['lat'] = train['geohash'].map(lambda x: coords[x][0])
train['lon'] = train['geohash'].map(lambda x: coords[x][1])
test['lat'] = test['geohash'].map(lambda x: coords[x][0])
test['lon'] = test['geohash'].map(lambda x: coords[x][1])


# ----------------------------------------------------
# 3. Target Stats Per Geohash (Day 48 Profile)
# ----------------------------------------------------
print("Extracting geohash historical statistics from Day 48 data...")
day48 = train[train['day'] == 48]
geo_stats = day48.groupby('geohash')['demand'].agg(['mean', 'std', 'max', 'min', 'median']).reset_index()
geo_stats.columns = ['geohash', 'geo_mean', 'geo_std', 'geo_max', 'geo_min', 'geo_median']

train = pd.merge(train, geo_stats, on='geohash', how='left')
test = pd.merge(test, geo_stats, on='geohash', how='left')


# ----------------------------------------------------
# 4. Daily Morning Profile (Minutes 0 to 120)
# ----------------------------------------------------
# We capture the baseline trend for the specific target day using the morning observations.
print("Computing morning baselines per day...")
morning_df = train[train['minutes'] <= 120]
morning_stats = morning_df.groupby(['geohash', 'day'])['demand'].agg(['mean', 'std', 'max']).reset_index()
morning_stats.columns = ['geohash', 'day', 'morning_mean', 'morning_std', 'morning_max']

# Obtain the last observed demand in the morning window (closest before or at minute 120)
morning_sorted = morning_df.sort_values(['geohash', 'day', 'minutes'])
morning_last = morning_sorted.groupby(['geohash', 'day']).last().reset_index()[['geohash', 'day', 'demand', 'minutes']]
morning_last.columns = ['geohash', 'day', 'morning_last_demand', 'morning_last_minutes']

morning_profile = pd.merge(morning_stats, morning_last, on=['geohash', 'day'], how='outer')

# Merge profiles back
train = pd.merge(train, morning_profile, on=['geohash', 'day'], how='left')

# For test, we look up Day 49's morning profile
morning_day49 = morning_profile[morning_profile['day'] == 49].drop(columns='day')
test = pd.merge(test, morning_day49, on='geohash', how='left')


# ----------------------------------------------------
# 5. Missing Values Imputation (Temperature)
# ----------------------------------------------------
print("Cleaning missing values in Temperature...")
global_median_temp = train['Temperature'].median()
geo_temp = day48.groupby('geohash')['Temperature'].median().reset_index()
geo_temp.columns = ['geohash', 'geo_temp_median']

train = pd.merge(train, geo_temp, on='geohash', how='left')
test = pd.merge(test, geo_temp, on='geohash', how='left')

train['Temperature'] = train['Temperature'].fillna(train['geo_temp_median']).fillna(global_median_temp)
test['Temperature'] = test['Temperature'].fillna(test['geo_temp_median']).fillna(global_median_temp)

train.drop(columns='geo_temp_median', inplace=True)
test.drop(columns='geo_temp_median', inplace=True)


# ----------------------------------------------------
# 6. Categorical Encoding & Time Encoding
# ----------------------------------------------------
print("Label encoding categorical features...")
cat_features = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
for col in cat_features:
    le = LabelEncoder()
    combined = pd.concat([train[col].astype(str), test[col].astype(str)], axis=0)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

# Create cyclical sine/cosine encoders and forecasting steps ahead
train_samples = train[(train['day'] == 48) & (train['minutes'] >= 135) & (train['minutes'] <= 825)].copy()

for df in [train_samples, test]:
    df['sin_minutes'] = np.sin(2 * np.pi * df['minutes'] / 1440.0)
    df['cos_minutes'] = np.cos(2 * np.pi * df['minutes'] / 1440.0)
    df['steps_ahead'] = (df['minutes'] - 120) / 15

# Training variables
features = [
    'lat', 'lon',
    'geo_mean', 'geo_std', 'geo_max', 'geo_min', 'geo_median',
    'morning_mean', 'morning_std', 'morning_max', 'morning_last_demand', 'morning_last_minutes',
    'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather',
    'sin_minutes', 'cos_minutes', 'steps_ahead', 'minutes'
]

X = train_samples[features]
y = train_samples['demand']
X_test = test[features]


# ----------------------------------------------------
# 7. 5-Fold Cross-Validation, Ensembling & Training
# ----------------------------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Save Out-Of-Fold predictions
oof_lgb = np.zeros(len(train_samples))
oof_xgb = np.zeros(len(train_samples))
oof_cat = np.zeros(len(train_samples))

# Save Test predictions
preds_lgb = np.zeros(len(test))
preds_xgb = np.zeros(len(test))
preds_cat = np.zeros(len(test))

print("\nStarting K-Fold CV training...")
for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
    print(f"\n--- FOLD {fold} ---")
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    # 1. LightGBM
    model_lgb = lgb.LGBMRegressor(
        objective='regression', metric='rmse', n_estimators=1200, learning_rate=0.04,
        max_depth=8, num_leaves=64, subsample=0.8, colsample_bytree=0.8, random_state=42+fold,
        n_jobs=-1, verbose=-1
    )
    model_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    pred_va_lgb = model_lgb.predict(X_va)
    oof_lgb[val_idx] = pred_va_lgb
    preds_lgb += model_lgb.predict(X_test) / 5
    print(f"   LightGBM R2: {r2_score(y_va, pred_va_lgb):.4f}")
    
    # 2. XGBoost
    model_xgb = xgb.XGBRegressor(
        objective='reg:squarederror', n_estimators=1200, learning_rate=0.04,
        max_depth=7, subsample=0.8, colsample_bytree=0.8, random_state=42+fold, n_jobs=-1
    )
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    pred_va_xgb = model_xgb.predict(X_va)
    oof_xgb[val_idx] = pred_va_xgb
    preds_xgb += model_xgb.predict(X_test) / 5
    print(f"   XGBoost  R2: {r2_score(y_va, pred_va_xgb):.4f}")
    
    # 3. CatBoost
    model_cat = CatBoostRegressor(
        iterations=1200, learning_rate=0.04, depth=7, random_seed=42+fold, verbose=False
    )
    model_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50)
    pred_va_cat = model_cat.predict(X_va)
    oof_cat[val_idx] = pred_va_cat
    preds_cat += model_cat.predict(X_test) / 5
    print(f"   CatBoost R2: {r2_score(y_va, pred_va_cat):.4f}")

# Overall OOF metrics
r2_lgb = r2_score(y, oof_lgb)
r2_xgb = r2_score(y, oof_xgb)
r2_cat = r2_score(y, oof_cat)

oof_blend = (oof_lgb + oof_xgb + oof_cat) / 3
r2_blend = r2_score(y, oof_blend)

print("\n--- ENSEMBLE EVALUATION SUMMARY ---")
print(f"Overall LightGBM OOF R2 score: {r2_lgb:.5f}")
print(f"Overall XGBoost  OOF R2 score: {r2_xgb:.5f}")
print(f"Overall CatBoost OOF R2 score: {r2_cat:.5f}")
print(f"Overall Blended Ensemble R2:   {r2_blend:.5f} ({r2_blend * 100:.3f}% Score)")


# ----------------------------------------------------
# 8. Ensembled Test Predictions & Clipping
# ----------------------------------------------------
test_blend = (preds_lgb + preds_xgb + preds_cat) / 3

submission = pd.DataFrame({
    'Index': test['Index'],
    'demand': test_blend
})

# Physical bound constraint clip
submission['demand'] = submission['demand'].clip(0.0, 1.0)
submission.to_csv(SUBMISSION_PATH, index=False)
print(f"\nSaved ensembled predictions to: {SUBMISSION_PATH}")

# ----------------------------------------------------
# 9. Integrity Verification
# ----------------------------------------------------
print("\nRunning submission checks...")
sub_check = pd.read_csv(SUBMISSION_PATH)
assert len(sub_check) == 41778, f"Wrong length: {len(sub_check)}"
assert list(sub_check.columns) == ['Index', 'demand'], f"Wrong headers: {list(sub_check.columns)}"
assert sub_check['demand'].isnull().sum() == 0, "Missing values detected!"
assert sub_check['demand'].min() >= 0.0 and sub_check['demand'].max() <= 1.0, "Values out of bounds!"
print("Verification completed successfully! All submission standards met perfectly.")
