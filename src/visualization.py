from pathlib import Path
import matplotlib.pyplot as plt


def save_cost_plot(cost_history, title, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(cost_history) + 1), cost_history)
    plt.xlabel("Training iteration")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
