# Model Outputs

This is an output directory for the outputs of the various models run on the accelerometer data.
This will be produced after running the batch_run_py.sh and batch_run_r.sh scripts.

Once run, this should contain a folder for each model run:

- actinet
- accelerometer
- ggir_enmo
- ggir_abs
- output_actimetric

In addition, an extract folder is created, for extracting neatly extracting the time-series data, called:

- time_series

This folder contains subfolders for each model deployed on the wrist data:

- actinet
- accelerometer
- bakrania (ggir_enmo 32.6mg threshold)
- ggir_default (ggit_enmo 40mg threshold)
- fraysse (ggir_abs 62.5mg threshold)
- trost (actimetric)
