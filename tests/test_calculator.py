###############################################################################
"""
End-to-end tests of Calculator.calculate.
"""
import json
import asyncio
import pytest
from os.path import dirname, join, abspath

from Calculator import calculate

IN_JSON = join(dirname(abspath(__file__)), 'in_jsons', 'testCase01.json')


def loadInJson(overrides={}):
    with open(IN_JSON) as f: inJson = json.load(f)
    params = {p['name']: p for p in inJson['data']['params']}
    for name, value in overrides.items():
        if name in params: params[name]['value'] = value
        else: inJson['data']['params'].append({'name': name, 'value': value, 'valueType': 2})
    return inJson


@pytest.fixture(autouse=True)
def mlflowStore(tmp_path, monkeypatch):
    monkeypatch.setenv('MLFLOW_TRACKING_URI', 'sqlite:///' + str(tmp_path / 'mlflow.db'))


###############################################################################
def test_synthetic_run_with_baseline(tmp_path):
    out = asyncio.run(calculate(inJson=loadInJson({'output_dir': str(tmp_path), 'n_rows': 1000, 'target_function': 'linear'})))
    assert not isinstance(out, str), out
    result = out.flatten()
    assert result['data_check_passed'] is True
    assert result['r2_test'] > 0.9


def test_existing_csv_run(tmp_path):
    first = asyncio.run(calculate(inJson=loadInJson({'output_dir': str(tmp_path), 'n_rows': 300}))).flatten()
    out = asyncio.run(calculate(inJson=loadInJson({'dataset_mode': 'existing', 'csv_path': first['csv_path']})))
    assert not isinstance(out, str), out
    assert out.flatten()['n_rows'] == 300


@pytest.mark.parametrize('overrides, message', [
    ({'problemType': 'PROB09'}, 'problemType'),
    ({'dataset_mode': 'nope'}, 'dataset_mode'),
    ({'dataset_mode': 'existing'}, 'csv_path'),
    ({'test_size': 0.9}, 'test_size'),
    ({'target_column': 'y'}, 'target column'),
])
def test_bad_inputs_return_message(tmp_path, overrides, message):
    out = asyncio.run(calculate(inJson=loadInJson({'output_dir': str(tmp_path), **overrides})))
    assert isinstance(out, str) and message in out
