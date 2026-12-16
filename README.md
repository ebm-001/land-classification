# Land Classifier
This is the code for downloading satellite data, extracting features and training a model to classify cultivated or noncultivated land parcels. 

## Generating Data
First run the `generate_databoxes` script:
```
$ uv run python generate_databoxes.py --region data/set2/bbox.geojson --count 500 --nlcd data/nlcd.tiff --output-path data/set2
```
