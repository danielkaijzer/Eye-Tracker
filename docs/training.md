# Training the gaze CNN

Data is recorded and packed on the Jetson; training runs on any computer with a GPU.
How the data is split and why: `scripts/eyetracker/gaze_dataset.py`.

1. **Jetson:** label new moving-target runs (`python -m scripts.extras.label_recording
   <session>`), then pack everything into `data/gaze_training.npz` (~140 MB):

       python -m scripts.eyetracker.gaze_dataset

2. Copy that file to the training computer. It's images of an eye: not on GitHub.

3. **Training computer** (once), Python 3.12, from the repo root. This is the build for
   Windows with an NVIDIA card; it needs a recent NVIDIA driver:

       py -3.12 -m venv .venv
       .venv\Scripts\activate
       pip install torch --index-url https://download.pytorch.org/whl/cu132
       pip install numpy pandas opencv-contrib-python-headless

4. Train:

       python -m scripts.extras.train_gaze_cnn <path to>\gaze_training.npz

   The second line printed names the graphics card; "CPU (slow)" means torch can't see it.
   It prints the error on sittings the model never saw, next to the polynomial's, then
   saves `gaze_cnn.pt` (trained on everything) next to the data.

On the Jetson, PyTorch from `--index-url https://download.pytorch.org/whl/cpu` works in
the `et` env for tests, but a full run would take about 2 hours.
