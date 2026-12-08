############################################################################################
"""
Data checks for the template calculator.

checkSyntheticInputs: fills defaults, casts types and validates inputs for the synthetic
                      dataset generator (same idea as checkData in Production-Prediction-ML).
checkTabularData:     validates any CSV dataset before it goes into a model.

Swap these out for checks that fit your project's data. Keep the pattern: collect every
problem, then raise or return them all at once so the UI can show them together.
"""
############################################################################################
import os
import numpy as np
import pandas as pd

############################################################################################
TARGET_FUNCTIONS = ['linear', 'nonlinear']

SYNTHETIC_DEFAULTS = {
    'name':             'Synthetic_Dataset',
    'random_seed':      5195,
    'output_dir':       'Data/Synthetic',
    'n_rows':           2000,
    'n_features':       5,
    'n_informative':    3,         # features that actually drive the target
    'target_function':  'nonlinear',
    'noise_std':        0.1,
    'missing_fraction': 0.0,
    'max_rows':         5000000,
}

############################################################################################
def checkSyntheticInputs(inputData={}):
    """
    Fill defaults, cast types and validate synthetic dataset inputs.
    Collects every problem and raises once.
    """
    ########################################################################################
    data = dict(SYNTHETIC_DEFAULTS)
    data.update({k: v for k, v in inputData.items() if v is not None})
    errors = []
    for key in ['random_seed', 'n_rows', 'n_features', 'n_informative', 'max_rows']:
        try: data[key] = int(data[key])
        except (TypeError, ValueError): errors.append(f"{key} must be an integer, got {data[key]!r}")
    for key in ['noise_std', 'missing_fraction']:
        try: data[key] = float(data[key])
        except (TypeError, ValueError): errors.append(f"{key} must be a number, got {data[key]!r}")
    if errors: raise ValueError("Input check failed:\n  - " + "\n  - ".join(errors))
    ########################################################################################
    data['target_function'] = str(data['target_function']).lower()
    if data['target_function'] not in TARGET_FUNCTIONS:  errors.append(f"target_function must be one of {TARGET_FUNCTIONS}")
    if data['n_rows'] < 20:                              errors.append("n_rows must be >= 20")
    if data['n_rows'] > data['max_rows']:                errors.append(f"n_rows must be <= {data['max_rows']:,}")
    if data['n_features'] < 1:                           errors.append("n_features must be >= 1")
    if not (1 <= data['n_informative'] <= data['n_features']): errors.append("n_informative must be between 1 and n_features")
    if data['noise_std'] < 0:                            errors.append("noise_std must be >= 0")
    if not (0 <= data['missing_fraction'] < 0.5):        errors.append("missing_fraction must be in [0, 0.5)")
    ########################################################################################
    if errors: raise ValueError("Input check failed:\n  - " + "\n  - ".join(errors))
    return data

############################################################################################
def checkTabularData(csvPath='', target_column='target', min_rows=20, max_nan_fraction=0.2):
    """
    Validate a CSV dataset before modeling.
    :param csvPath:          Path to the CSV
    :param target_column:    Column to predict
    :param min_rows:         Minimum number of rows
    :param max_nan_fraction: Max share of missing values allowed in any column
    :return:                 dict with passed, errors, warnings, summary
    """
    ########################################################################################
    errors, warnings, summary = [], [], {}
    if not os.path.exists(csvPath):
        return {'passed': False, 'errors': [f"missing file: {csvPath}"], 'warnings': warnings, 'summary': summary}
    df = pd.read_csv(csvPath)
    ########################################################################################
    if target_column not in df.columns:
        return {'passed': False, 'errors': [f"target column {target_column!r} not in {list(df.columns)}"], 'warnings': warnings, 'summary': summary}
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric: errors.append(f"non-numeric columns: {non_numeric}")
    if len(df) < min_rows: errors.append(f"only {len(df)} rows, need at least {min_rows}")
    nan_frac = df.isna().mean()
    too_many = nan_frac[nan_frac > max_nan_fraction]
    if len(too_many): errors.append(f"too many missing values in {list(too_many.index)}")
    if df[target_column].isna().any(): warnings.append(f"{int(df[target_column].isna().sum())} rows missing the target will be dropped")
    numeric = df.select_dtypes(include='number')
    if len(numeric.columns) and not np.isfinite(numeric.to_numpy(dtype=float)[~numeric.isna().to_numpy()]).all():
        errors.append("infinite values present")
    constant = [c for c in numeric.columns if numeric[c].nunique(dropna=True) <= 1]
    if constant: warnings.append(f"constant columns: {constant}")
    ########################################################################################
    summary = {'n_rows': int(len(df)), 'n_features': int(len(df.columns) - 1), 'target_column': target_column}
    return {'passed': len(errors) == 0, 'errors': errors, 'warnings': warnings, 'summary': summary}
############################################################################################
