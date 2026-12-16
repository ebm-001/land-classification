import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.mask
from rasterio.windows import Window, bounds
from scipy.ndimage import uniform_filter
from shapely import Polygon


def find_all_squares(mask: np.ndarray, L: int):
    # Compute local mean over LxL windows; 'constant' pads edges with 0
    local_mean = uniform_filter(mask, size=L, mode="constant", cval=0.0)

    # A window of all 1s has a mean of 1.0 (use tolerance for float precision)
    # is_square = local_mean > (1.0 - 0.5 / (L * L))
    is_square = local_mean == 1

    # uniform_filter centers the window at index (L // 2); shift back to
    # top-left corners
    offset = L // 2
    valid_centers = np.argwhere(is_square)
    top_left_coords = valid_centers - offset

    return top_left_coords


def run(cliargs: argparse.Namespace) -> None:
    bbox = gpd.read_file(cliargs.region).geometry[0].__geo_interface__
    with rasterio.open(cliargs.nlcd) as dset:
        arr, transform = rasterio.mask.mask(
            dset, [bbox], crop=True, filled=True
        )
        crs = dset.crs

    arr = arr[0]
    squares_ag = find_all_squares((arr == 81) | (arr == 82), 20)
    squares_nonag = find_all_squares((arr != 81) & (arr != 82), 20)

    rng = np.random.default_rng()
    squares_ag_sample = rng.choice(
        squares_ag, size=cliargs.count, replace=False, axis=0
    )
    squares_nonag_sample = rng.choice(
        squares_nonag, size=cliargs.count, replace=False, axis=0
    )

    windows_ag = [Window(c[1], c[0], 20, 20) for c in squares_ag_sample]
    windows_nonag = [Window(c[1], c[0], 20, 20) for c in squares_nonag_sample]

    shapes_ag = [Polygon(bounds(win, transform)) for win in windows_ag]
    shapes_nonag = [Polygon(bounds(win, transform)) for win in windows_nonag]

    output_path = Path(cliargs.output_path)
    gdf_ag = gpd.GeoDataFrame(
        data={"id": [f"ag-{i:05d}" for i in range(len(shapes_ag))]},
        geometry=shapes_ag,
        crs=crs,
    )
    gdf_ag.to_file(output_path / "ag.geojson")

    gdf_nonag = gpd.GeoDataFrame(
        data={"id": [f"nonag-{i:05d}" for i in range(len(shapes_nonag))]},
        geometry=shapes_nonag,
        crs=crs,
    )
    gdf_nonag.to_file(output_path / "nonag.geojson")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="generate databoxes")
    parser.add_argument("--region", required=True, type=str)
    parser.add_argument("--count", required=True, type=int)
    parser.add_argument("--nlcd", required=True, type=str)
    parser.add_argument("--output-path", required=True, type=str)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
