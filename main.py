import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew
from matplotlib.animation import FuncAnimation

# =========================================
# LOAD DATA
# =========================================

try:

    df = pd.read_csv("data/data/dataset_original.csv")

    print("Dataset loaded successfully!\n")

    print(df.head())

except Exception as e:

    print("Error loading dataset:", e)

# =========================================
# DATA CLEANING
# =========================================

try:

    print("\nCleaning dataset...")

    # Remove duplicates
    df = df.drop_duplicates()

    # Handle missing values
    numeric_columns = df.select_dtypes(include=[np.number]).columns

    df[numeric_columns] = df[numeric_columns].fillna(
        df[numeric_columns].mean()
    )

    print("Missing values handled.")

    print("Duplicate rows removed.")

except Exception as e:

    print("Cleaning Error:", e)

# =========================================
# DESCRIPTIVE STATISTICS
# =========================================

try:

    print("\nDESCRIPTIVE STATISTICS\n")

    numeric_df = df.select_dtypes(include=[np.number])

    for column in numeric_df.columns:

        mean_val = np.mean(numeric_df[column])

        median_val = np.median(numeric_df[column])

        std_val = np.std(numeric_df[column])

        var_val = np.var(numeric_df[column])

        print(f"\nCOLUMN: {column}")

        print(f"Mean: {mean_val:.2f}")

        print(f"Median: {median_val:.2f}")

        print(f"Standard Deviation: {std_val:.2f}")

        print(f"Variance: {var_val:.2f}")

        skewness = skew(numeric_df[column])

        print(f"Skewness: {skewness:.2f}")

except Exception as e:

    print("Statistics Error:", e)

# =========================================
# DATA SPREAD ANALYSIS
# =========================================

try:

    print("\nDATA SPREAD ANALYSIS\n")

    for column in numeric_df.columns:

        minimum = numeric_df[column].min()

        maximum = numeric_df[column].max()

        range_value = maximum - minimum

        print(f"{column}")

        print(f"Minimum: {minimum:.2f}")

        print(f"Maximum: {maximum:.2f}")

        print(f"Data Spread (Range): {range_value:.2f}\n")

except Exception as e:

    print("Data Spread Error:", e)

# =========================================
# OUTLIER DETECTION
# =========================================

try:

    print("\nOUTLIER DETECTION\n")

    for column in numeric_df.columns:

        Q1 = numeric_df[column].quantile(0.25)

        Q3 = numeric_df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR

        upper_bound = Q3 + 1.5 * IQR

        outliers = numeric_df[
            (numeric_df[column] < lower_bound) |
            (numeric_df[column] > upper_bound)
        ]

        print(f"{column}: {len(outliers)} outliers detected")

except Exception as e:

    print("Outlier Detection Error:", e)

# =========================================
# CORRELATION ANALYSIS
# =========================================

try:

    print("\nCORRELATION MATRIX\n")

    correlation_matrix = numeric_df.corr()

    print(correlation_matrix)

except Exception as e:

    print("Correlation Error:", e)

# =========================================
# COMPARATIVE ANALYSIS
# =========================================

try:

    print("\nCOMPARATIVE ANALYSIS\n")

    columns = numeric_df.columns

    if len(columns) >= 2:

        col1 = columns[0]

        col2 = columns[1]

        mean1 = numeric_df[col1].mean()

        mean2 = numeric_df[col2].mean()

        print(f"Average {col1}: {mean1:.2f}")

        print(f"Average {col2}: {mean2:.2f}")

        if mean1 > mean2:

            print(f"{col1} has larger average values.")

        else:

            print(f"{col2} has larger average values.")

except Exception as e:

    print("Comparative Analysis Error:", e)

# =========================================
# HISTOGRAM
# =========================================

try:

    numeric_df.hist(figsize=(10, 6))

    plt.tight_layout()

    plt.savefig("outputs/histogram.png")

    plt.close()

    print("\nHistogram saved.")

except Exception as e:

    print("Histogram Error:", e)

# =========================================
# BOXPLOT
# =========================================

try:

    plt.figure(figsize=(10, 6))

    sns.boxplot(data=numeric_df)

    plt.savefig("outputs/boxplot.png")

    plt.close()

    print("Boxplot saved.")

except Exception as e:

    print("Boxplot Error:", e)

# =========================================
# HEATMAP
# =========================================

try:

    plt.figure(figsize=(10, 6))

    sns.heatmap(correlation_matrix, annot=True)

    plt.savefig("outputs/heatmap.png")

    plt.close()

    print("Heatmap saved.")

except Exception as e:

    print("Heatmap Error:", e)

# =========================================
# SCATTERPLOT
# =========================================

try:

    columns = numeric_df.columns

    if len(columns) >= 2:

        plt.figure(figsize=(8, 5))

        plt.scatter(
            numeric_df[columns[0]],
            numeric_df[columns[1]]
        )

        plt.xlabel(columns[0])

        plt.ylabel(columns[1])

        plt.savefig("outputs/scatterplot.png")

        plt.close()

        print("Scatterplot saved.")

except Exception as e:

    print("Scatterplot Error:", e)

print("\nPROJECT COMPLETED SUCCESSFULLY")

# =========================================
# ANIMATION 1
# =========================================

try:

    columns = numeric_df.columns

    if len(columns) >= 1:

        data = numeric_df[columns[0]].head(20).values

        fig, ax = plt.subplots()

        ax.set_xlim(0, len(data))

        ax.set_ylim(min(data), max(data))

        line, = ax.plot([], [])

        x_data = []
        y_data = []

        def update(frame):

            x_data.append(frame)

            y_data.append(data[frame])

            line.set_data(x_data, y_data)

            return line,

        ani = FuncAnimation(
            fig,
            update,
            frames=len(data),
            interval=100
        )

        ani.save(
            "outputs/animation1.gif",
            writer="pillow"
        )

        plt.close()

        print("Animation 1 saved.")

except Exception as e:

    print("Animation 1 Error:", e)

# =========================================
# ANIMATION 2
# =========================================

try:

    columns = numeric_df.columns

    if len(columns) >= 2:

        x = numeric_df[columns[0]].head(20).values

        y = numeric_df[columns[1]].head(20).values

        fig, ax = plt.subplots()

        ax.set_xlim(min(x), max(x))

        ax.set_ylim(min(y), max(y))

        scatter = ax.scatter([], [])

        def update(frame):

            scatter.set_offsets(
                np.column_stack((x[:frame], y[:frame]))
            )

            return scatter,

        ani = FuncAnimation(
            fig,
            update,
            frames=len(x),
            interval=100
        )

        ani.save(
            "outputs/animation2.gif",
            writer="pillow"
        )

        plt.close()

        print("Animation 2 saved.")

except Exception as e:

    print("Animation 2 Error:", e)