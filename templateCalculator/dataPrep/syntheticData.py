############################################################################################
"""
Synthetic dataset generator for the template.

Makes a tabular regression dataset where only some features drive the target, so a model
has real signal to find and you know the answer:
    linear      target = sum of weights * informative features + noise
    nonlinear   adds a sine term and an interaction between the first two informative features

Writes:
    data.csv         feature_01 ... feature_NN, target
    manifest.json    inputs, which features are informative, their true weights

Replace this with a generator that looks like your project's data. Output goes to a
gitignored folder and stays local.
"""
############################################################################################
import os
import sys
import json
import numpy as np
import pandas as pd
from os.path import dirname, join, isabs, abspath

try:
    from dataPrep.dataChecks import checkSyntheticInputs
    from dataPrep.inputWrapper import standardInputWrapper
except ImportError:
    from .dataChecks import checkSyntheticInputs
    from .inputWrapper import standardInputWrapper

REPO_ROOT = dirname(dirname(dirname(abspath(__file__))))

############################################################################################
def generateSyntheticDataset(inputData={}):
    """
    Build and write a synthetic dataset.
    :param inputData: Flat dict (from standardInputWrapper). Missing keys fall back to defaults.
    :return:          (manifest dict, path to data.csv)
    """
    ########################################################################################
    data = checkSyntheticInputs(inputData=inputData)
    rng = np.random.default_rng(data['random_seed'])
    out = data['output_dir'] if isabs(data['output_dir']) else join(REPO_ROOT, data['output_dir'])
    os.makedirs(out, exist_ok=True)
    ########################################################################################
    n, p, k = data['n_rows'], data['n_features'], data['n_informative']
    X = rng.normal(0, 1, (n, p))
    informative = sorted(rng.choice(p, size=k, replace=False).tolist())
    weights = rng.uniform(0.5, 2.0, k) * rng.choice([-1, 1], k)
    y = X[:, informative] @ weights
    if data['target_function'] == 'nonlinear':
        a = X[:, informative[0]]
        b = X[:, informative[1]] if k > 1 else a
        y = y + 1.5 * np.sin(2 * a) + 0.8 * a * b
    y = y + rng.normal(0, data['noise_std'] * max(np.std(y), 1e-12), n)
    ########################################################################################
    cols = [f"feature_{i + 1:02d}" for i in range(p)]
    df = pd.DataFrame(X, columns=cols)
    if data['missing_fraction'] > 0:
        df = df.mask(rng.random(df.shape) < data['missing_fraction'])
    df['target'] = y
    csv_path = join(out, 'data.csv')
    df.round(6).to_csv(csv_path, index=False)
    ########################################################################################
    manifest = {'name': data['name'], 'synthetic': True, 'random_seed': data['random_seed'],
                'files': {'data': 'data.csv'}, 'target_column': 'target',
                'informative_features': [cols[i] for i in informative], 'true_weights': weights.round(4).tolist(),
                'inputs': data}
    with open(join(out, 'manifest.json'), 'w') as f: json.dump(manifest, f, indent=2)
    print(f"Synthetic dataset: {n:,} rows, {p} features ({k} informative) written to {out}")
    return manifest, csv_path

############################################################################################
def main():
    thisDirName = dirname(abspath(__file__))
    fileName = sys.argv[1] if len(sys.argv) > 1 else join(thisDirName, '..', '..', 'tests', 'in_jsons', 'testCase01.json')
    with open(fileName) as json_file: inJson = json.load(json_file)
    generateSyntheticDataset(inputData=standardInputWrapper(inJson=inJson))

############################################################################################
if __name__ == "__main__":
    main()
############################################################################################
