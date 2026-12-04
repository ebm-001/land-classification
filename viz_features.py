import argparse
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import make_classification

from utils import (
    boxplot_features,
    compute_features,
    plot_feature_density,
    plot_feature_scatter,
    plot_timeseries,
    read_data,
)


def main(cliargs: argparse.Namespace) -> None:
    data_path = Path(cliargs.data_path)
    output_path = Path(cliargs.output_path)

    videos, labels, names = read_data(data_path)
    labels_arr = np.array(labels)

    ts_path = output_path / "timeseries"
    ts_path.mkdir(exist_ok=True)
    for video, name in zip(videos, names, strict=True):
        fig, _ = plot_timeseries(video)
        fig.savefig(ts_path / f"{name}.png", dpi=300)
        plt.close(fig)

    features = compute_features(videos)

    box_fig = boxplot_features(features, labels_arr)
    box_fig.savefig(output_path / "boxplot.png", dpi=300)

    scatter_fig = plot_feature_scatter(features, labels_arr)
    scatter_fig.savefig(output_path / "scatter.png", dpi=300)

    density_fig = plot_feature_density(features, labels_arr)
    density_fig.savefig(output_path / "density.png", dpi=300)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize data")
    parser.add_argument("--data-path", required=True, type=str)
    parser.add_argument("--output-path", required=True, type=str)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
