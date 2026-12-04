from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns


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


def plot_default_distribution(df):
    counts = df["DEFAULT"].value_counts().sort_index()

    labels = ["No Default", "Default"]
    colors = ["#4C78A8", "#E45756"]

    plt.figure(figsize=(5, 5))

    plt.pie(
        counts,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors,
        explode=(0.02, 0.02),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11}
    )

    plt.title("Default Class Distribution", fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_correlation(df):
    correlation = df.corr(numeric_only=True)

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.8}
    )

    plt.title("Feature Correlation Matrix", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()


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


def plot_default_rate(df, column):
    default_rate = (
        df.groupby(column)["DEFAULT"]
        .mean()
        .mul(100)
        .reset_index()
    )

    plt.figure(figsize=(7, 4))

    ax = sns.barplot(
        data=default_rate,
        x=column,
        y="DEFAULT",
        color="#4C78A8"
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f%%",
            padding=3
        )

    plt.title(f"Default Rate by {column}", fontsize=13)
    plt.xlabel(column)
    plt.ylabel("Default Rate (%)")

    plt.ylim(0, default_rate["DEFAULT"].max() * 1.15)

    plt.tight_layout()
    plt.show()


def plot_histogram_by_default(df, column, bins=20):
    plt.figure(figsize=(7, 4))

    sns.histplot(
        data=df,
        x=column,
        hue="DEFAULT",
        bins=bins,
        element="step",
        stat="count"
    )

    plt.title(f"{column} Distribution by Default Status", fontsize=13)
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()
