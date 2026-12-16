# Land Classifier
This is the code for downloading satellite data, extracting features and training a model to classify cultivated or noncultivated land parcels.

## Pre-requisites
You must have the UV environment manager installed. See [this page](https://docs.astral.sh/uv/getting-started/installation/) for more info. Once UV is installed, you must run
```
$ uv sync
```

to install the package dependencies for this codebase.

## Generating Data
First, download and unzip the NLCD 2025 raster:
```
$ curl https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_LndCov_2025_CU_C1V2.zip --output data/Annual_NLCD_LndCov_2025_CU_C1V2.zip
$ unzip data/Annual_NLCD_LndCov_2025_CU_C1V2.zip
```

Next, run the `generate_databoxes` script:
```
$ uv run python generate_databoxes.py --region data/set2/bbox.geojson --count 500 --nlcd data/Annual_NLCD_LndCov_2025_CU_C1V2.tif --output-path data/set2
```

Next, run `download_imagery` script twice, one for cultivated, and another for noncultivated:
```
$ uv run python download_imagery.py --input-path data/set2/ag.geojson --output-path data/set2/all/cultivated
$ uv run python download_imagery.py --input-path data/set2/nonag.geojson --output-path data/set2/all/noncultivated
```

Finally, manually split the data files into three groups: training, validation, and test, and put them in directories `data/set2/split/train/cultivated`, etc. Since the data boxes are already randomized, you can simply take the first 300 and put them in the training folder, the next 100 and put them in the validation folder, etc.

## Training Model
Run the `train_model` script. To run the logistic regression model with the six NIR features, use the following command:
```
$ uv run python train_model.py --features mean-nir std-nir max-nir min-nir amp-nir frac-nir --train-data-path data/set2/split/train/ --output-path data/set2/output/ --test-data-path data/set2/split/test/ --validation-data-path data/set2/split/val/ --model-type log_loss --nepochs 500 --learning-rate optimal --eta0 1e-5
```

To see all possible parameters, run with `--help` option. To see all possible values for `--features` see the list in `utils.py`. To use all 24 features, run without the `--features` argument.