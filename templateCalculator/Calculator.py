##########################################################
import os
import json
import time
import asyncio
import numpy as np
import pandas as pd
import mlflow
from os.path import dirname, join, isabs, abspath
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from dataPrep.inputWrapper import standardInputWrapper
from dataPrep.outputWrapper import standardOutputWrapper
from dataPrep.mlFlowConfig import setupMLFlow
from dataPrep.dataChecks import checkTabularData
from dataPrep.syntheticData import generateSyntheticDataset, REPO_ROOT

PROBLEM_TYPES = ['PROB01', 'PROB02', 'PROB03', 'PROB04']


##########################################################
def checkData(inputData={}):
    """
    Calculator-level input checks. Synthetic generator inputs are checked inside
    generateSyntheticDataset (checkSyntheticInputs).
    """
    ######################################################
    inputData["name"] = inputData.get("name", "Template_Results")
    inputData["problemType"] = str(inputData.get("problemType", "PROB01")).upper()
    inputData["dataset_mode"] = str(inputData.get("dataset_mode", "synthetic")).lower()
    inputData["target_column"] = str(inputData.get("target_column", "target"))
    inputData["test_size"] = float(inputData.get("test_size", 0.3))
    inputData["split_seed"] = int(inputData.get("split_seed", 0))
    ######################################################
    if inputData["problemType"] not in PROBLEM_TYPES:
        raise ValueError(f"problemType must be one of {PROBLEM_TYPES}, got {inputData['problemType']!r}")
    if inputData["dataset_mode"] not in ("synthetic", "existing"):
        raise ValueError(f"dataset_mode must be 'synthetic' or 'existing', got {inputData['dataset_mode']!r}")
    if not (0.05 <= inputData["test_size"] <= 0.5):
        raise ValueError("test_size must be between 0.05 and 0.5")
    if inputData["dataset_mode"] == "existing":
        path = inputData.get("csv_path", "")
        if not path: raise ValueError("dataset_mode 'existing' needs csv_path")
        inputData["csv_path"] = path if isabs(path) else join(REPO_ROOT, path)
        if not os.path.exists(inputData["csv_path"]):
            raise ValueError(f"CSV not found: {inputData['csv_path']}")
    ######################################################
    return inputData


##########################################################
def runBaseline(df=pd.DataFrame(), inputData={}):
    """
    Example model so the template does something end to end: linear regression baseline.
    Split first, then fit the scaler inside the pipeline on train only, so nothing leaks.
    Replace or extend with your project's models.
    """
    ######################################################
    target = inputData["target_column"]
    df = df.dropna(subset=[target])
    X, y = df.drop(columns=[target]), df[target]
    X = X.fillna(X.median())
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=inputData["test_size"], random_state=inputData["split_seed"])
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
    pred = model.predict(X_test)
    return {"r2_test": float(r2_score(y_test, pred)),
            "rmse_test": float(np.sqrt(mean_squared_error(y_test, pred))),
            "n_train": int(len(X_train)), "n_test": int(len(X_test))}


##########################################################
async def calculate(inJson={}):
    ######################################################
    setupMLFlow()
    ######################################################
    try:
        inputData = standardInputWrapper(inJson=inJson)
        output_wrapper = standardOutputWrapper()
        inputData = checkData(inputData=inputData)
        startTime = time.time()
        ##################################################
        with mlflow.start_run(run_name=f"pipeline_{inputData['name']}") as run:
            mlflow.set_tags({"dataset_mode": inputData["dataset_mode"], "problemType": inputData["problemType"]})
            if inputData["dataset_mode"] == "synthetic":
                _, csv_path = generateSyntheticDataset(inputData=inputData)
            else:
                csv_path = inputData["csv_path"]
            ##############################################
            report = checkTabularData(csvPath=csv_path, target_column=inputData["target_column"])
            mlflow.log_metrics({"data_check_passed": float(report["passed"]),
                                "n_errors": len(report["errors"]), "n_warnings": len(report["warnings"])})
            if not report["passed"]:
                raise ValueError("Data check failed:\n  - " + "\n  - ".join(report["errors"]))
            df = pd.read_csv(csv_path)
            ##############################################
            results = {}
            if inputData["problemType"] == "PROB01":
                # Example: linear regression baseline
                results = runBaseline(df=df, inputData=inputData)
            if inputData["problemType"] == "PROB02":
                # Your next model plugs in here
                pass
            if inputData["problemType"] == "PROB03":
                pass
            if inputData["problemType"] == "PROB04":
                pass
            if results:
                mlflow.log_metrics({k: v for k, v in results.items() if isinstance(v, float)})
            ##############################################
            output_wrapper.add_param(name="data_check_passed", value=report["passed"], value_type=1)
            output_wrapper.add_param(name="n_rows", value=report["summary"]["n_rows"])
            output_wrapper.add_param(name="csv_path", value=csv_path, value_type=3)
            output_wrapper.add_param(name="mlflow_run_id", value=run.info.run_id, value_type=3)
            for k, v in results.items():
                output_wrapper.add_param(name=k, value=round(v, 5) if isinstance(v, float) else v)
            output_wrapper.add_table(name="warnings", array=report["warnings"])
        ##################################################
        print("The total numerical time is " + str(np.round(time.time() - startTime, 5)) + " seconds")
        print("Completed Calculation")
        return output_wrapper
    except Exception as e:
        print("\nError Message: " + str(e) + "\n")
        return str(e)


##########################################################
async def main():
    ######################################################
    fileDirName = join(dirname(abspath(__file__)), "..", "tests", "in_jsons", "testCase01.json")
    with open(fileDirName) as json_file:
        inJson = json.load(json_file)
    output_wrapper = await calculate(inJson=inJson)
    if not isinstance(output_wrapper, str):
        print(json.dumps(output_wrapper.flatten(), indent=2))


##########################################################
if __name__ == "__main__":
    asyncio.run(main())
##########################################################
