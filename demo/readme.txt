Run these commands from the demo directory.

1. Generate the two synthetic inputs:
   python make_demo_inputs.py

2. Obtain the image enhancement checkpoint and its matching normalization
   configuration from the corresponding author. Place the files at
   ckpt/image_quality_enhancement_step_0050000.pt and ../labels/data_info.json,
   or pass their local paths using --ckpt and --data_info.

3. Run the model:
   python inference.py

4. Run visualize.ipynb after inference to view the inputs and predictions.
   The notebook writes NIfTI files to visualize/.
