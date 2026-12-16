import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pystac
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.mask import mask
from rasterio.warp import reproject, transform_geom

# Sentinel-2 SCL classes to mask out:
# 0: No Data, 1: Saturated/Defective, 3: Cloud Shadow,
# 8: Cloud Medium Prob, 9: Cloud High Prob, 10: Thin Cirrus, 11: Snow/Ice
INVALID_SCL_VALUES = {0, 1, 3, 8, 9, 10, 11}


def read_masked_scene(
    item: pystac.Item,
    geom_4326: dict,
    target_shape: tuple[int, int] | None = None,
):
    band_arrays = []
    ref_transform = None
    ref_crs = None
    ref_shape = target_shape

    bands = ["red", "green", "blue", "nir"]
    for band in bands:
        href = item.assets[band].href
        with rasterio.open(href) as src:
            geom_in_src_crs = transform_geom("EPSG:4326", src.crs, geom_4326)
            cropped, transform = mask(src, [geom_in_src_crs], crop=True, filled=True)
            arr = cropped[0].astype(np.float32)

            if ref_transform is None:
                ref_transform = transform
                ref_crs = src.crs
                if ref_shape is None:
                    ref_shape = arr.shape

            # Align to reference (H, W) grid if a subsequent scene differs slightly
            if arr.shape != ref_shape:
                aligned = np.full(ref_shape, np.nan, dtype=np.float32)
                reproject(
                    source=arr,
                    destination=aligned,
                    src_transform=transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=Resampling.nearest,
                )
                arr = aligned

            band_arrays.append(arr)

    stacked_bands = np.stack(band_arrays, axis=0)  # (4, H, W)

    # SCL is 20 m on Sentinel-2 L2A, so we have to resample
    scl_href = item.assets["scl"].href
    scl_aligned = np.zeros(ref_shape, dtype=np.uint8)
    with rasterio.open(scl_href) as scl_src:
        reproject(
            source=rasterio.band(scl_src, 1),
            destination=scl_aligned,
            src_transform=scl_src.transform,
            src_crs=scl_src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest,
        )

    invalid_mask = np.isin(scl_aligned, list(INVALID_SCL_VALUES))
    stacked_bands[:, invalid_mask] = np.nan

    return stacked_bands, ref_shape


def run(cliargs: argparse.Namespace) -> None:
    out_path = Path(cliargs.output_path)

    gdf = gpd.read_file(cliargs.input_path)
    if gdf.empty:
        print("No features found in GeoJSON.")
        return

    # Ensure geometries are in WGS84 for STAC queries and transform_geom
    if gdf.crs is not None and gdf.crs.to_string() != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    stac_url = "https://earth-search.aws.element84.com/v1"
    client = Client.open(stac_url)

    for idx, row in gdf.iterrows():
        feature_id = row["id"] if "id" in gdf.columns and row["id"] is not None else idx
        geom_4326 = row.geometry.__geo_interface__

        search = client.search(
            collections=["sentinel-2-l2a"],
            intersects=geom_4326,
            datetime="2025-05-01/2025-09-30",
        )
        items = list(search.items())
        items.sort(key=lambda it: it.datetime or "")

        if len(items) == 0:
            print(f"Feature {feature_id}: 0 scenes found; skipping.")
            continue

        scene_cubes = []
        target_shape = None

        for item in items:
            try:
                cube, shape = read_masked_scene(
                    item, geom_4326, target_shape=target_shape
                )
                if target_shape is None:
                    target_shape = shape
                scene_cubes.append(cube)
            except Exception as exc:
                print(
                    f"Feature {feature_id} | Scene {item.id}: skipped due to error ({exc})"
                )

        if len(scene_cubes) == 0:
            print(f"Feature {feature_id}: no usable scene arrays produced; skipping.")
            continue

        result = np.stack(scene_cubes, axis=0)  # (T, 4, H, W)
        save_file = out_path / f"{feature_id}.npy"
        np.save(save_file, result)
        print(f"Saved {save_file} with shape {result.shape}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download imagery.")
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--input-path", type=str, required=True)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
