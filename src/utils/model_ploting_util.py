import pandas
import matplotlib.pyplot as plt


def plot_model(df: pandas.DataFrame):
    plt.figure(figsize=(6, 6))
    plt.scatter(df['Actual'], df['Predicted'], alpha=0.7, edgecolors='k')

    # Plot the 45-degree diagonal reference line (y = x)
    min_val = min(df['Actual'].min(), df['Predicted'].min())
    max_val = max(df['Actual'].max(), df['Predicted'].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')

    plt.title('Actual vs. Predicted')
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()