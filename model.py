from typing import Literal

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import hinge_loss, log_loss
from sklearn.utils import shuffle
from tqdm import tqdm


def fit_model(
    model_type: Literal["log_loss", "hinge"],
    n_epochs: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    tolerance: float,
    learning_rate: Literal["constant", "optimal"],
    eta0: float,
    max_iter_no_loss: int = 5,
    quiet: bool = False,
) -> tuple[SGDClassifier, float, list[float], list[float]]:

    classifier = SGDClassifier(
        loss=model_type, max_iter=1000, learning_rate=learning_rate, eta0=eta0
    )

    train_losses = []
    test_losses = []
    # test_accuracies = []
    # test_precisions = []
    # test_recalls = []
    no_loss_count = 0
    prev_loss = np.inf
    best_loss = np.inf
    best_weights = None

    for epoch in tqdm(range(n_epochs), disable=quiet):
        X_shuf, y_shuf = shuffle(X_train, y_train, random_state=epoch)
        classifier.partial_fit(X_shuf, y_shuf, classes=[0, 1])

        if model_type == "log_loss":
            y_prob_train = classifier.predict_proba(X_train)
            y_prob_test = classifier.predict_proba(X_test)
            cur_loss = log_loss(y_test, y_prob_test)
            cur_train_loss = log_loss(y_train, y_prob_train)
        else:
            y_prob_train = classifier.decision_function(X_train)
            y_prob_test = classifier.decision_function(X_test)
            cur_loss = hinge_loss(y_test, y_prob_test, labels=[0, 1])
            cur_train_loss = hinge_loss(y_train, y_prob_train, labels=[0, 1])

        train_losses.append(cur_train_loss)
        test_losses.append(cur_loss)

        # y_pred_test = np.argmax(y_prob_test, axis=1)
        # test_accuracies.append(accuracy_score(y_test, y_pred_test))
        # test_precisions.append(precision_score(y_test, y_pred_test))
        # test_recalls.append(recall_score(y_test, y_pred_test))

        if cur_loss < best_loss:
            best_loss = cur_loss
            best_weights = classifier.coef_.copy(), classifier.intercept_.copy()

        if prev_loss - cur_loss < tolerance:
            no_loss_count += 1
        else:
            no_loss_count = 0

        if no_loss_count == max_iter_no_loss:
            break

        prev_loss = cur_loss

    if best_weights is not None:
        classifier.coef_ = best_weights[0]
        classifier.intercept_ = best_weights[1]

    return classifier, best_loss, train_losses, test_losses
