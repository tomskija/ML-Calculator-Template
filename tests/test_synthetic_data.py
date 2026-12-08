"""
Tests for the synthetic data generator and data checks. Swap these out along with them.
"""
import os
import numpy as np
import pandas as pd
import pytest

from dataPrep.dataChecks import checkSyntheticInputs, checkTabularData
from dataPrep.syntheticData import generateSyntheticDataset


def test_defaults_pass():
    assert checkSyntheticInputs({})['n_rows'] == 2000


@pytest.mark.parametrize('overrides, message', [
    ({'n_rows': 5}, 'n_rows must be >= 20'),
    ({'n_informative': 9}, 'n_informative'),
    ({'target_function': 'cubic'}, 'target_function'),
    ({'missing_fraction': 0.9}, 'missing_fraction'),
])
def test_bad_inputs_raise(overrides, message):
    with pytest.raises(ValueError, match=message):
        checkSyntheticInputs(overrides)


def test_generated_data_passes_checks(tmp_path):
    manifest, path = generateSyntheticDataset({'output_dir': str(tmp_path), 'n_rows': 500, 'missing_fraction': 0.02})
    report = checkTabularData(path)
    assert report['passed'], report['errors']
    df = pd.read_csv(path)
    assert list(df.columns) == [f'feature_{i:02d}' for i in range(1, 6)] + ['target']
    assert len(manifest['informative_features']) == 3


def test_informative_features_carry_the_signal(tmp_path):
    manifest, path = generateSyntheticDataset({'output_dir': str(tmp_path), 'n_rows': 3000, 'target_function': 'linear', 'noise_std': 0.05})
    df = pd.read_csv(path)
    corr = df.corr()['target'].drop('target').abs()
    informative = set(manifest['informative_features'])
    assert corr[list(informative)].min() > corr.drop(list(informative)).max()


def test_same_seed_same_data(tmp_path):
    _, a = generateSyntheticDataset({'output_dir': str(tmp_path / 'a'), 'n_rows': 100})
    _, b = generateSyntheticDataset({'output_dir': str(tmp_path / 'b'), 'n_rows': 100})
    assert pd.read_csv(a).equals(pd.read_csv(b))


def test_check_catches_problems(tmp_path):
    p = tmp_path / 'bad.csv'
    pd.DataFrame({'a': ['x'] * 5, 'target': [1, 2, 3, 4, np.nan]}).to_csv(p, index=False)
    report = checkTabularData(str(p))
    assert not report['passed']
    assert any('non-numeric' in e for e in report['errors']) and any('only 5 rows' in e for e in report['errors'])
    assert 'missing file' in checkTabularData(str(tmp_path / 'nope.csv'))['errors'][0]
    assert 'target column' in checkTabularData(str(p), target_column='y')['errors'][0]
