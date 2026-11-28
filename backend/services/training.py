"""Model training routines with interchangeable optimization algorithms."""

import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error

from backend.algorithms.optimizers import Optimizer

OPTIMIZER_LABELS = {
    "batch_gd": "Batch Gradient Descent",
    "sgd": "Stochastic Gradient Descent",
    "mini_batch_gd": "Mini-batch Gradient Descent",
    "momentum": "Momentum",
    "adagrad": "AdaGrad",
    "rmsprop": "RMSProp",
    "adam": "Adam",
}

MODEL_LABELS = {
    "linear_regression": "Linear Regression",
    "logistic_regression": "Logistic Regression",
    "neural_network": "Neural Network",
}


def sigmoid(values):
    values = np.clip(values, -35, 35)
    return 1.0 / (1.0 + np.exp(-values))


def prepare_data(frame, target_column, feature_columns, model, test_size, random_seed):
    if target_column not in frame.columns:
        raise ValueError("The selected target column is not present in the dataset.")
    if not feature_columns:
        raise ValueError("Select at least one input feature.")
    if target_column in feature_columns:
        raise ValueError("The target column cannot also be used as an input feature.")

    selected = frame[feature_columns + [target_column]].copy()
    selected = selected.replace([np.inf, -np.inf], np.nan).dropna()
    if len(selected) < 10:
        raise ValueError("At least 10 complete rows are required for training.")

    try:
        x = selected[feature_columns].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Selected input features must be numeric. Encode categorical columns before training.") from error

    y_raw = selected[target_column]
    if model == "logistic_regression":
        labels = np.unique(y_raw)
        if len(labels) != 2:
            raise ValueError("Logistic Regression currently supports exactly two target classes.")
        encoder = LabelEncoder()
        y = encoder.fit_transform(y_raw).astype(float).reshape(-1, 1)
        class_names = [str(value) for value in encoder.classes_]
        task = "classification"
    else:
        try:
            y = y_raw.to_numpy(dtype=float).reshape(-1, 1)
        except (TypeError, ValueError) as error:
            raise ValueError("The selected target must be numeric for regression and neural-network training.") from error
        class_names = None
        task = "regression"

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_seed,
        stratify=y.ravel() if task == "classification" else None
    )

    x_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(x_train)
    x_test = x_scaler.transform(x_test)

    if task == "regression":
        y_scaler = StandardScaler()
        y_train = y_scaler.fit_transform(y_train)
        y_test_scaled = y_scaler.transform(y_test)
    else:
        y_scaler = None
        y_test_scaled = y_test

    return x_train, x_test, y_train, y_test, y_test_scaled, x_scaler, y_scaler, class_names, task


def model_forward(model, x, parameters):
    if model in {"linear_regression", "logistic_regression"}:
        weights, bias = parameters
        logits = x @ weights + bias
        return sigmoid(logits) if model == "logistic_regression" else logits

    first_weights, first_bias, output_weights, output_bias = parameters
    hidden = np.tanh(x @ first_weights + first_bias)
    logits = hidden @ output_weights + output_bias
    return (sigmoid(logits) if model == "logistic_regression" else logits), hidden


def calculate_loss_and_gradients(model, x, y, parameters, l2):
    sample_count = len(x)

    if model in {"linear_regression", "logistic_regression"}:
        weights, bias = parameters
        prediction = model_forward(model, x, parameters)
        if model == "logistic_regression":
            clipped = np.clip(prediction, 1e-8, 1 - 1e-8)
            loss = -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
            output_gradient = (prediction - y) / sample_count
        else:
            loss = np.mean((prediction - y) ** 2) / 2
            output_gradient = (prediction - y) / sample_count

        loss += l2 * float(np.sum(weights ** 2)) / 2
        weight_gradient = x.T @ output_gradient + l2 * weights
        bias_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        return float(loss), [weight_gradient, bias_gradient]

    first_weights, first_bias, output_weights, output_bias = parameters
    prediction, hidden = model_forward(model, x, parameters)

    if model == "logistic_regression":
        clipped = np.clip(prediction, 1e-8, 1 - 1e-8)
        loss = -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
        output_gradient = (prediction - y) / sample_count
    else:
        loss = np.mean((prediction - y) ** 2) / 2
        output_gradient = (prediction - y) / sample_count

    loss += l2 * (np.sum(first_weights ** 2) + np.sum(output_weights ** 2)) / 2
    output_weight_gradient = hidden.T @ output_gradient + l2 * output_weights
    output_bias_gradient = np.sum(output_gradient, axis=0, keepdims=True)
    hidden_gradient = (output_gradient @ output_weights.T) * (1 - hidden ** 2)
    first_weight_gradient = x.T @ hidden_gradient + l2 * first_weights
    first_bias_gradient = np.sum(hidden_gradient, axis=0, keepdims=True)

    gradients = [
        first_weight_gradient, first_bias_gradient,
        output_weight_gradient, output_bias_gradient
    ]
    return float(loss), gradients


def train_experiment(frame, config):
    model = config.model
    if model == "logistic_regression" and config.dataset_id == "diabetes":
        raise ValueError("Choose a classification dataset for Logistic Regression.")
    if model == "linear_regression" and config.dataset_id in {"breast_cancer", "iris"}:
        raise ValueError("Choose a regression dataset for Linear Regression.")
    if model not in MODEL_LABELS:
        raise ValueError("Unknown model selection.")
    if config.optimizer not in OPTIMIZER_LABELS:
        raise ValueError("Unknown optimization algorithm.")

    (
        x_train, x_test, y_train, y_test, y_test_scaled,
        x_scaler, y_scaler, class_names, task
    ) = prepare_data(
        frame, config.target_column, config.feature_columns,
        model, config.test_size, config.random_seed
    )

    rng = np.random.default_rng(config.random_seed)
    feature_count = x_train.shape[1]
    output_count = 1
    if model == "neural_network":
        hidden_count = config.hidden_units
        parameters = [
            rng.normal(0, 0.12, (feature_count, hidden_count)),
            np.zeros((1, hidden_count)),
            rng.normal(0, 0.12, (hidden_count, output_count)),
            np.zeros((1, output_count))
        ]
    else:
        parameters = [
            rng.normal(0, 0.01, (feature_count, output_count)),
            np.zeros((1, output_count))
        ]

    optimizer = Optimizer(config.optimizer, config.learning_rate)
    batch_size = len(x_train) if config.optimizer == "batch_gd" else (
        1 if config.optimizer == "sgd" else config.batch_size
    )
    loss_history = []
    start_time = time.perf_counter()

    for _epoch in range(config.epochs):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch_x = x_train[indices]
            batch_y = y_train[indices]
            _, gradients = calculate_loss_and_gradients(
                model, batch_x, batch_y, parameters, config.l2
            )
            parameters = optimizer.update(parameters, gradients)

        epoch_loss, _ = calculate_loss_and_gradients(
            model, x_train, y_train, parameters, config.l2
        )
        if not np.isfinite(epoch_loss):
            raise ValueError("Training became numerically unstable. Try a smaller learning rate.")
        loss_history.append(float(epoch_loss))

    training_time = time.perf_counter() - start_time
    train_prediction = model_forward(model, x_train, parameters)
    test_prediction = model_forward(model, x_test, parameters)

    if model == "neural_network":
        train_prediction = train_prediction[0]
        test_prediction = test_prediction[0]

    if task == "classification":
        train_classes = (train_prediction.ravel() >= 0.5).astype(int)
        test_classes = (test_prediction.ravel() >= 0.5).astype(int)
        train_score = accuracy_score(y_train.ravel(), train_classes)
        test_score = accuracy_score(y_test.ravel(), test_classes)
        metric_values = {
            "accuracy": {"train": float(train_score), "test": float(test_score)}
        }
        score_label = f"{test_score * 100:.2f}% accuracy"
        final_prediction_summary = {
            "classes": class_names,
            "positive_class": class_names[1]
        }
    else:
        train_original = y_scaler.inverse_transform(train_prediction)
        test_original = y_scaler.inverse_transform(test_prediction)
        train_actual = y_scaler.inverse_transform(y_train)
        test_actual = y_test

        train_r2 = r2_score(train_actual, train_original)
        test_r2 = r2_score(test_actual, test_original)
        test_mae = mean_absolute_error(test_actual, test_original)
        metric_values = {
            "r2": {"train": float(train_r2), "test": float(test_r2)},
            "mae": {"train": float(mean_absolute_error(train_actual, train_original)),
                    "test": float(test_mae)}
        }
        score_label = f"R² {test_r2:.3f}"
        final_prediction_summary = {"test_mae": float(test_mae)}

    return {
        "dataset_id": config.dataset_id,
        "model": model,
        "model_label": MODEL_LABELS[model],
        "optimizer": config.optimizer,
        "optimizer_label": OPTIMIZER_LABELS[config.optimizer],
        "final_train_loss": float(loss_history[-1]),
        "loss_history": loss_history,
        "training_time_seconds": float(training_time),
        "metrics": {
            "values": metric_values,
            "test_score_label": score_label,
            "prediction_summary": final_prediction_summary
        },
        "samples_used": {
            "training": int(len(x_train)),
            "testing": int(len(x_test))
        },
        "parameters": {
            "learning_rate": config.learning_rate,
            "epochs": config.epochs,
            "batch_size": batch_size,
            "l2": config.l2
        }
    }
