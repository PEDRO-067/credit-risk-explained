from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import time

def optimize_hyperparameters(X_train, y_train, model, params_space, n_iter=50, n_splits=5, scoring='f1'):

    start_time = time.time()

    random_search = RandomizedSearchCV(
        estimator = model,
        param_distributions=params_space,
        n_iter = n_iter,
        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        ),
        scoring = scoring,
        n_jobs = -1,
        random_state = 42,
    )

    random_search.fit(X_train, y_train)

    total_time = (time.time() - start_time) / 60

    print(f"Optimization completed in {total_time:.2f} minutes")
    print("Best Parameters:")
    for param, value in random_search.best_params_.items():
        print(f"   - {param}: {value}")

    return random_search.best_estimator_, random_search.best_params_


def train_and_evaluate(X_train, y_train, X_test, y_test, model):

    # Verify if the model is already trained
    if not hasattr(model, "classes_"):
        trained_model = model.fit(X_train, y_train)
    else:
        print("Model passed as parameter is already trained")
        trained_model = model

    y_pred = trained_model.predict(X_test)

    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=6))

    return y_pred, trained_model


def plot_confusion_matrix(y_test, y_pred, title_name="Confusion Matrix"):
    
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="rocket",
        linecolor="white",
        linewidths=1
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title_name)

    plt.show()
    