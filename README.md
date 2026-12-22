# Optimizing an ML Pipeline in Azure

## Overview
This project is part of the Udacity Azure ML Nanodegree.
In this project, we build and optimize an Azure ML pipeline using the Python SDK and a provided Scikit-learn model.
This model is then compared to an Azure AutoML run.

## Useful Resources
- [ScriptRunConfig Class](https://docs.microsoft.com/en-us/python/api/azureml-core/azureml.core.scriptrunconfig?view=azure-ml-py)
- [Configure and submit training runs](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-set-up-training-targets)
- [HyperDriveConfig Class](https://docs.microsoft.com/en-us/python/api/azureml-train-core/azureml.train.hyperdrive.hyperdriveconfig?view=azure-ml-py)
- [How to tune hyperparamters](https://docs.microsoft.com/en-us/azure/machine-learning/how-to-tune-hyperparameters)


## Summary
The dataset contains bank marketing observations and the target column `y`, which indicates whether a customer subscribed to a term deposit. The task is a binary classification problem.

The solution compares an Azure ML HyperDrive-tuned Scikit-learn Logistic Regression model with an Azure AutoML classifier. Final model selection should use the accuracy reported by the best run in each experiment.

## Scikit-learn Pipeline
The pipeline loads `bankmarketing_train.csv` through `TabularDatasetFactory`, cleans categorical and binary features in `train.py`, splits the data into stratified 80/20 train/test sets, and fits `LogisticRegression`.

HyperDrive uses random parameter sampling over regularization strength `C` and `max_iter`. Random sampling is efficient for a small search space because it evaluates independent parameter combinations without the cost of a full grid search.

A Bandit early stopping policy monitors `Accuracy` at each evaluation interval and terminates runs that lag the running target by more than the configured 10% slack factor. This reduces wasted compute on underperforming runs.

## AutoML
AutoML is configured for classification with `accuracy` as the primary metric and five-fold cross-validation. Azure AutoML automatically compares compatible preprocessing configurations and classifiers, then returns the best fitted model and its generated hyperparameters.

## Pipeline comparison
After both runs complete, compare `Accuracy` from the best HyperDrive child run and the best AutoML run. The HyperDrive model optimizes only regularization strength and iteration count for a fixed Logistic Regression architecture. AutoML can select alternate algorithms and preprocessing choices, so it may achieve a higher score but with more complexity.

## Future work
Future experiments could increase the HyperDrive search space, add feature scaling, tune a regularization penalty, use more cross-validation folds, enable more AutoML models, and evaluate precision, recall, ROC AUC, and calibration. These changes could improve minority-class performance and provide a better cost-versus-quality comparison.

## Proof of cluster clean up
Run the following after recording the experiment results:

```python
compute_target.delete()
```
