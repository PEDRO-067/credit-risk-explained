import shap
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def plot_waterfall(model, X, id=0, max_display=20):
    x_instance = X.loc[[id]]

    explainer = shap.Explainer(model)
    explanation = explainer(x_instance)

    shap.plots.waterfall(
        explanation[0],
        max_display=max_display
    )

class SHAP:
    """
    Evaluates global feature importance using SHAP values.
    """

    def __init__(self, model, x_train) -> None:
        self.model = model
        self.x_train = x_train
        self._shap_exp = None

    def _compute_shap_values(self) -> shap.Explanation:
        """
        Computes SHAP explanation values.
        """
        if self._shap_exp is None:
            explainer = shap.Explainer(self.model)
            self._shap_exp = explainer(self.x_train)
        return self._shap_exp

    def shap_importance(self) -> pd.DataFrame:
        """
        Calculates the mean absolute SHAP value for each feature across all instances.
        """
        shap_vals = self._compute_shap_values().values
        mean_importance = np.abs(shap_vals).mean(axis=0)

        return pd.DataFrame({
            "Feature": self.x_train.columns,
            "Importance": mean_importance,
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    def plot_beeswarm(self):
        """
        Generates and displays a SHAP beeswarm plot for global feature evaluation.
        """
        shap.plots.beeswarm(self._compute_shap_values())



def plot_xai_importance(df, title="Feature Importance", top_n=15, x_col="Importance", y_col="Feature"):
    """
    Plot the feature importance scores provided by the XAI methods (SHAP, LOCO, PFI) in a bar plot.
    """

    top_features = df.head(top_n)

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=top_features,
        x=x_col,
        y=y_col,
        hue=y_col,
        palette="viridis",
        legend=False,
    )

    plt.title(f"{title} (Top {top_n})", fontsize=14, fontweight="bold")
    plt.xlabel("Importance Score", fontsize=12)
    plt.ylabel("Features", fontsize=12)

    plt.tight_layout()

    plt.show()
    plt.close()
