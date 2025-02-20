import argparse
import os
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.io as sio
from tqdm.auto import tqdm
from PIL import Image  # For creating GIF


parser = argparse.ArgumentParser()
parser.add_argument('-examples', default=1, help='Samples per day to visualize', type=int)
parser.add_argument('-type', default='training', help='Type of data to visualize', choices=['training', 'testing'])
args = parser.parse_args()


def visualize_radar_data(data_path, data_type, examples, num_classes=10):
    assert data_path.exists(), "Data path does not exist"
    os.makedirs("results/range-azymuth", exist_ok=True)

    # Load all data at once
    all_data = []
    for day in range(3):
        file_path = data_path / f"{data_type}_data_day_{day}.mat"
        data = sio.loadmat(file_path)
        x = data[f"{data_type}_data"].astype("float32").clip(0) / 1000.0
        y = data[f"{data_type}_labels"]
        all_data.append((x, y))

    # Create a single figure with subplots for visualization
    fig, axs = plt.subplots(3, num_classes, figsize=(num_classes, 10))
    plt.subplots_adjust(hspace=0.3, wspace=0.1)

    gif_frames = []  # To store frames for the GIF

    for example in tqdm(range(examples), desc="Generating visualizations"):
        for day, (x, y) in enumerate(all_data):
            for i in range(num_classes):
                try:
                    idx = np.where(y == i)[0][example]
                    ax = axs[day, i]
                    ax.imshow(x[idx, :, :], aspect="auto")
                    if day == 0:
                        ax.set_title(f"Label: {y[idx][0]}", fontsize=10, pad=10)
                    if i == 0:
                        ax.set_ylabel(f"Day {day + 1}", fontsize=10, labelpad=10)
                    ax.set_xticks([])
                    ax.set_yticks([])
                except IndexError:
                    axs[day, i].axis("off")  # Turn off axes for missing examples

        # Save the image without the GIF indicator
        plt.suptitle("Radar Data Visualization", fontsize=14, fontweight="bold", y=0.95)
        output_path = f"results/range-azymuth/visualize_{data_type}_{example + 1}.png"
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

        # Add an indicator for the GIF (e.g., "Sample X")
        plt.suptitle(f"Radar Data Visualization (Sample {example + 1})", fontsize=14, fontweight="bold", y=0.95)
        gif_path = f"results/range-azymuth/temp_gif_frame_{example + 1}.png"
        plt.savefig(gif_path, dpi=150, bbox_inches="tight")

        # Add the GIF frame
        gif_frames.append(Image.open(gif_path))
        for ax in axs.flat:
            ax.clear()  # Clear axes for the next example

    plt.close(fig)  # Close the figure to free up memory

    # Create GIF
    gif_path = f"results/range-azymuth/{data_type}_visualization.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=500,  # Duration for each frame in ms
        loop=0  # Infinite loop
    )
    print(f"GIF created at {gif_path}")

    # Clean up temporary files
    for frame_path in Path("results/range-azymuth").glob("temp_gif_frame_*.png"):
        frame_path.unlink()


if __name__ == "__main__":
    data_path = Path("data/radar")
    visualize_radar_data(data_path, args.type, args.examples)
