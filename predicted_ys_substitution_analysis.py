import pandas as pd
import numpy as np
import re
import pickle
import json
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def comp_key(formula):
    toks = re.findall(r'([A-Z][a-z]?)([0-9]*\.?[0-9]*)', str(formula))
    comp = {}
    for el, amt in toks:
        if el:
            comp[el] = comp.get(el, 0.0) + (float(amt) if amt else 1.0)
    tot = sum(comp.values()) or 1.0
    sig = tuple(sorted((el, round(comp[el]/tot, 2)) for el in comp))
    return str(sig)

np.random.seed(42)

with open('/mnt/user-data/uploads/advanced_results_YS.pkl','rb') as f:
    ys_best = pickle.load(f)['XGBoost']['best_params']
with open('/mnt/user-data/uploads/advanced_results_UTS.pkl','rb') as f:
    uts_best = pickle.load(f)['XGBoost']['best_params']

def make_model(best_params, seed=42):
    # Map tuned XGBoost params onto HistGradientBoostingRegressor (xgboost unavailable, no network).
    return HistGradientBoostingRegressor(
        max_depth=best_params['max_depth'],
        learning_rate=best_params['learning_rate'],
        l2_regularization=best_params['reg_lambda'],
        max_iter=600,
        random_state=seed,
    )

df_ys = pd.read_csv('/mnt/user-data/uploads/hea_final_features_YS.csv')
df_uts = pd.read_csv('/mnt/user-data/uploads/hea_final_features_UTS.csv')
assert (df_ys['FORMULA'].values == df_uts['FORMULA'].values).all()

groups = df_uts['FORMULA'].apply(comp_key)
n_groups = groups.nunique()
print(f"{len(df_uts)} rows -> {n_groups} unique composition groups")

# ---- Step 1: out-of-fold predicted YS, tuned hyperparameters, same folds throughout ----
feat_cols_ys = [c for c in df_ys.columns if c not in ['FORMULA', 'PROPERTY: YS (MPa)']]
X_ys = df_ys[feat_cols_ys].copy().fillna(df_ys[feat_cols_ys].median(numeric_only=True))
y_ys = df_ys['PROPERTY: YS (MPa)'].values

gkf = GroupKFold(n_splits=5)
splits = list(gkf.split(X_ys, y_ys, groups))

oof_pred_ys = np.zeros(len(df_uts))
ys_fold_r2 = []
for tr, va in splits:
    m = make_model(ys_best)
    m.fit(X_ys.iloc[tr], y_ys[tr])
    p = m.predict(X_ys.iloc[va])
    oof_pred_ys[va] = p
    ys_fold_r2.append(r2_score(y_ys[va], p))

print(f"YS GroupKFold R2 (tuned-param HistGB) = {np.mean(ys_fold_r2):.4f} +/- {np.std(ys_fold_r2):.4f}  "
      f"(manuscript XGBoost: 0.7226 +/- 0.0627)")
oof_r2 = r2_score(y_ys, oof_pred_ys)
print(f"Out-of-fold predicted-YS overall R2 = {oof_r2:.4f}")

# ---- Step 2: UTS with measured vs predicted YS, same folds, tuned UTS hyperparameters ----
feat_cols_uts = [c for c in df_uts.columns if c not in ['FORMULA', 'PROPERTY: UTS (MPa)']]
X_uts_measured = df_uts[feat_cols_uts].copy().fillna(df_uts[feat_cols_uts].median(numeric_only=True))
y_uts = df_uts['PROPERTY: UTS (MPa)'].values

X_uts_predicted = X_uts_measured.copy()
X_uts_predicted['PROPERTY: YS (MPa)'] = oof_pred_ys

r2_m, rmse_m, mae_m = [], [], []
r2_p, rmse_p, mae_p = [], [], []
for tr, va in splits:
    m1 = make_model(uts_best)
    m1.fit(X_uts_measured.iloc[tr], y_uts[tr])
    p1 = m1.predict(X_uts_measured.iloc[va])
    r2_m.append(r2_score(y_uts[va], p1)); rmse_m.append(np.sqrt(mean_squared_error(y_uts[va], p1))); mae_m.append(mean_absolute_error(y_uts[va], p1))

    m2 = make_model(uts_best)
    m2.fit(X_uts_predicted.iloc[tr], y_uts[tr])
    p2 = m2.predict(X_uts_predicted.iloc[va])
    r2_p.append(r2_score(y_uts[va], p2)); rmse_p.append(np.sqrt(mean_squared_error(y_uts[va], p2))); mae_p.append(mean_absolute_error(y_uts[va], p2))

print("\n" + "="*72)
print("FINAL RESULT — UTS GroupKFold accuracy, measured vs predicted YS input")
print("="*72)
print(f"Measured YS as feature : R2 = {np.mean(r2_m):.4f} +/- {np.std(r2_m):.4f} | RMSE = {np.mean(rmse_m):.1f} +/- {np.std(rmse_m):.1f} | MAE = {np.mean(mae_m):.1f} +/- {np.std(mae_m):.1f}")
print(f"Predicted YS as feature: R2 = {np.mean(r2_p):.4f} +/- {np.std(r2_p):.4f} | RMSE = {np.mean(rmse_p):.1f} +/- {np.std(rmse_p):.1f} | MAE = {np.mean(mae_p):.1f} +/- {np.std(mae_p):.1f}")
print(f"\nDelta R2   = {np.mean(r2_p) - np.mean(r2_m):.4f}")
print(f"Delta RMSE = {np.mean(rmse_p) - np.mean(rmse_m):.1f} MPa")
print(f"Delta MAE  = {np.mean(mae_p) - np.mean(mae_m):.1f} MPa")

results = {
    'n_rows': len(df_uts), 'n_groups': int(n_groups),
    'ys_groupkfold_r2_tunedparam': [float(np.mean(ys_fold_r2)), float(np.std(ys_fold_r2))],
    'oof_predicted_ys_overall_r2': float(oof_r2),
    'uts_measured_ys': {'r2': [float(np.mean(r2_m)), float(np.std(r2_m))],
                         'rmse': [float(np.mean(rmse_m)), float(np.std(rmse_m))],
                         'mae': [float(np.mean(mae_m)), float(np.std(mae_m))]},
    'uts_predicted_ys': {'r2': [float(np.mean(r2_p)), float(np.std(r2_p))],
                          'rmse': [float(np.mean(rmse_p)), float(np.std(rmse_p))],
                          'mae': [float(np.mean(mae_p)), float(np.std(mae_p))]},
    'delta_r2': float(np.mean(r2_p) - np.mean(r2_m)),
    'delta_rmse': float(np.mean(rmse_p) - np.mean(rmse_m)),
    'delta_mae': float(np.mean(mae_p) - np.mean(mae_m)),
    'note': 'XGBoost unavailable in this environment (no network); tuned hyperparameters from advanced_results_*.pkl mapped onto sklearn HistGradientBoostingRegressor (max_depth, learning_rate, l2_regularization). Same GroupKFold splits used throughout; YS predictions are strictly out-of-fold.'
}
with open('predicted_ys_substitution_FINAL.json','w') as f:
    json.dump(results, f, indent=2)
print("\nSaved predicted_ys_substitution_FINAL.json")
