from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

FEATURE_NAMES = [
    "mean-red",
    "mean-green",
    "mean-blue",
    "mean-nir",
    "std-red",
    "std-green",
    "std-blue",
    "std-nir",
    "min-red",
    "min-green",
    "min-blue",
    "min-nir",
    "max-red",
    "max-green",
    "max-blue",
    "max-nir",
    "amp-red",
    "amp-green",
    "amp-blue",
    "amp-nir",
    "frac-red",
    "frac-green",
    "frac-blue",
    "frac-nir"
]


def read_video(path: PathLike[str] | str) -> np.ndarray:
    """Read and process a video array from a file."""

    raw_video = np.load(path)

    video = raw_video / 10000
    video[raw_video == 0] = np.nan

    mean_video = np.nanmean(video, axis=(2, 3))

    return mean_video


def read_data(
    path: PathLike[str] | str,
) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Read and process data set."""

    videos = []
    labels = []
    names = []

    cultivated_path = Path(path) / "cultivated"
    npy_files = cultivated_path.glob("*.npy")
    for npy_file in npy_files:
        video = read_video(npy_file)
        videos.append(video)
        labels.append(1)
        names.append(npy_file.stem)

    non_cultivated_path = Path(path) / "noncultivated"
    npy_files = non_cultivated_path.glob("*.npy")
    for npy_file in npy_files:
        video = read_video(npy_file)
        videos.append(video)
        labels.append(0)
        names.append(npy_file.stem)

    return videos, labels, names


def plot_timeseries(video: np.ndarray) -> tuple[Figure, Axes]:
    bands = ["red", "green", "blue", "nir"]
    colors = ["red", "green", "blue", "black"]

    fig, ax = plt.subplots(figsize=(6, 4))
    T, B = video.shape
    x = np.arange(T)
    for b in range(B):
        curve = video[:, b]
        mask = ~np.isnan(curve)

        ax.plot(x[mask], curve[mask], label=bands[b], color=colors[b])
        ax.set_xlabel("Time")
        ax.set_ylabel("Reflectance")
        ax.legend()

    return fig, ax


def boxplot_features(features: np.ndarray, labels: np.ndarray) -> Figure:
    fig, axes = plt.subplots(2, 1, figsize=(20, 10))
    flat_axes = axes.flatten()
    
    features_0 = features[labels == 0, :]
    flat_axes[0].boxplot(features_0, tick_labels=FEATURE_NAMES)
    flat_axes[0].tick_params(axis="x", rotation=90)
    flat_axes[0].set_xlabel("Feature")
    flat_axes[0].set_ylabel("Value")
    flat_axes[0].set_title("Non Cultivated")

    features_1 = features[labels == 1, :]
    flat_axes[1].boxplot(features_1, tick_labels=FEATURE_NAMES)
    flat_axes[1].tick_params(axis="x", rotation=90)
    flat_axes[1].set_xlabel("Feature")
    flat_axes[1].set_ylabel("Value")
    flat_axes[1].set_title("Cultivated")
    
    fig.tight_layout()
    return fig


def plot_feature_scatter(features: np.ndarray, labels: np.ndarray) -> Figure:
    nrows = 6
    ncols = 4
    F = features.shape[1]
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    flat_axes = axes.flatten()

    for f in range(F):
        ax = flat_axes[f]
        ax.scatter(
            features[:, f], labels, c=labels, cmap=ListedColormap(["red", "green"])
        )
        ax.set_xlabel(FEATURE_NAMES[f])
        ax.set_ylabel("Cultivated")
        ax.set_yticks([0, 1])

    fig.tight_layout()
    return fig


def plot_feature_density(features: np.ndarray, labels: np.ndarray) -> Figure:
    nrows = 6
    ncols = 4
    F = features.shape[1]
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    flat_axes = axes.flatten()

    for f in range(F):
        ax = flat_axes[f]
        bin_edges = np.histogram_bin_edges(features[:, f], 20)

        ax.hist(
            features[labels == 0, f],
            bins=bin_edges,
            density=True,
            histtype="step",
            color="red",
            alpha=1,
        )
        ax.hist(
            features[labels == 1, f],
            bins=bin_edges,
            density=True,
            histtype="step",
            color="green",
            alpha=1,
        )
        ax.set_xlabel(FEATURE_NAMES[f])
        ax.set_ylabel("Density")

    fig.tight_layout()
    return fig


def get_features(video: np.ndarray) -> np.ndarray:
    threshold = 0.5
    means = np.nanmean(video, axis=0)
    stds = np.nanstd(video, axis=0)
    mins = np.nanmin(video, axis=0)
    maxs = np.nanmax(video, axis=0)
    amps = maxs - mins
    mask = video >= threshold
    fraction = np.count_nonzero(mask, axis=0) / video.shape[0]

    features = np.concatenate([means, stds, mins, maxs, amps, fraction])
    return features


def compute_features(videos: list[np.ndarray]) -> np.ndarray:
    feature_list = []
    for video in videos:
        features = get_features(video)
        feature_list.append(features)

    feature_matrix = np.vstack(feature_list)
    return feature_matrix


def select_features(features: np.ndarray, names: list[str]) -> np.ndarray:
    if len(names) == 0:
        return features

    indices = []
    for name in names:
        idx = FEATURE_NAMES.index(name)
        indices.append(idx)

    selected = features[:, indices]

    return selected



def plot_loss_curve(train_losses: list[float], test_losses: list[float]) -> Figure:
    fig, ax = plt.subplots()
    ax.plot(range(len(train_losses)), train_losses, label="Train Loss")
    ax.plot(range(len(test_losses)), test_losses, label="Test Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    fig.legend()
    return fig
