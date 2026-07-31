from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


def split_data(df, target='DEFAULT'):
    y = df[target]
    X = df.drop(target, axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size = 0.2,
        random_state = 42,
        shuffle = True,
        stratify = y
    )

    return X_train, X_test, y_train, y_test


def plot_boxplots(
    data,
    columns,
    hue=None,
    title="",
    xlabel="",
    ylabel="",
    figsize=(12, 5),
    color="#4C72B0",
    palette="Set2",
    showfliers=True,
):
    """
    Plot grouped boxplots for multiple variables.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataframe.

    columns : list
        List of numerical columns to plot.

    hue : str, optional
        Categorical column used to split the boxplots
        (e.g. 'DEFAULT').

    title : str
        Figure title.

    xlabel : str
        X-axis label.

    ylabel : str
        Y-axis label.
    """

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=figsize)

    if hue is None:

        sns.boxplot(
            data=data[columns],
            color=color,
            linewidth=1,
            width=0.6,
            fliersize=1 if showfliers else 0,
            showfliers=showfliers
        )

    else:

        plot_df = data.melt(
            id_vars=hue,
            value_vars=columns,
            var_name="Variable",
            value_name="Value"
        )

        sns.boxplot(
            data=plot_df,
            x="Variable",
            y="Value",
            hue=hue,
            palette=palette,
            linewidth=1,
            width=0.6,
            fliersize=1 if showfliers else 0,
            showfliers=showfliers
        )

        plt.legend(
            title=hue,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            borderaxespad=0
        )

    plt.title(title, fontsize=14)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    sns.despine()

    plt.tight_layout()
    plt.show()


