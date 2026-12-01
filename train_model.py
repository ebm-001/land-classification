import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from model import fit_model
from utils import compute_features, plot_loss_curve, read_data


def main(cliargs: argparse.Namespace) -> None:
    train_data_path = Path(cliargs.train_data_path)
    validation_data_path = Path(cliargs.validation_data_path)
    output_path = Path(cliargs.output_path)

    # videos, labels, _ = read_data(train_data_path)
    # y_train = np.array(labels)
    # X_train = compute_features(videos)
    #
    # videos, labels, _ = read_data(validation_data_path)
    # y_val = np.array(labels)
    # X_val = compute_features(videos)

    X, y = make_classification(n_samples=1000, n_features=5, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    classifier, best_loss, train_losses, test_losses = fit_model(
        cliargs.model_type,
        cliargs.nepochs,
        X_train,
        y_train,
        X_val,
        y_val,
        cliargs.tolerance,
        cliargs.learning_rate,
        cliargs.eta0,
        cliargs.max_iter_no_loss,
        cliargs.quiet,
    )

    joblib.dump(classifier, output_path / "model.joblib")
    fig = plot_loss_curve(train_losses, test_losses)
    fig.savefig(output_path / "loss_curve.png")

    y_pred = classifier.predict(X_val)
    val_accuracy = accuracy_score(y_val, y_pred)
    val_precision = precision_score(y_val, y_pred)
    val_recall = recall_score(y_val, y_pred)

    print(f"Loss: {best_loss}")
    print(f"Accuracy: {val_accuracy}")
    print(f"Precision: {val_precision}")
    print(f"Recall: {val_recall}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize data")
    parser.add_argument("--train-data-path", required=True, type=str)
    parser.add_argument("--output-path", required=True, type=str)
    parser.add_argument("--validation-data-path", required=True, type=str)
    parser.add_argument(
        "--model-type",
        required=True,
        type=str,
        choices=["log_loss", "hinge", "perceptron"],
    )
    parser.add_argument("--nepochs", required=True, type=int)
    parser.add_argument("--tolerance", required=True, type=float)
    parser.add_argument(
        "--learning-rate", required=True, type=str, choices=["constant", "optimal"]
    )
    parser.add_argument("--eta0", required=True, type=float)
    parser.add_argument("--max-iter-no-loss", default=5, type=int)
    parser.add_argument("--quiet", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
