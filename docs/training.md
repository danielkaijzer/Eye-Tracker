# Training the gaze CNN

Data is recorded and packed on the Jetson; training runs on any computer with a GPU.
How the data is split and why: `scripts/eyetracker/gaze_dataset.py`.

1. **Jetson:** label new moving-target runs (`python -m scripts.extras.label_recording
   <session>`), then pack everything into `data/gaze_training.npz` (~210 MB):

       python -m scripts.eyetracker.gaze_dataset

2. Copy that file to the training computer. It's images of an eye: not on GitHub.

3. **Training computer** (once): install Git and Python 3.12, and update the NVIDIA
   driver. Then in a Command Prompt (this PyTorch build is for Windows with an NVIDIA
   card):

       git clone https://github.com/danielkaijzer/Eye-Tracker.git
       cd Eye-Tracker
       py -3.12 -m venv .venv
       .venv\Scripts\activate
       pip install torch --index-url https://download.pytorch.org/whl/cu132
       pip install numpy pandas opencv-contrib-python-headless

4. Train:

       python -m scripts.extras.train_gaze_cnn <path to>\gaze_training.npz

   The second line printed names the graphics card; "CPU (slow)" means torch can't see it.
   It prints the error on sittings the model never saw, next to the polynomial's, then
   saves `gaze_cnn.pt` (trained on everything) next to the data.

   In a new Command Prompt, run `.venv\Scripts\activate` in the repo folder first.

5. Copy `gaze_cnn.pt` back to `data/` on the Jetson, and keep the printed output. The App
   loads it at startup and draws its gaze as a green dot; no calibration needed.

6. **After every training run, check the README's accuracy numbers.** Train 3 seeds
   (`--seed 0`, `1`, `2`, each with its own `--out`), then for each one:

       python -m scripts.extras.simulate_recenter data/<name>_held_out.csv

   Average the "Degrees" table's `cnn` row over the seeds, never the best seed: `after_deg`
   is the README's one-point correction, `before_deg` no correction. If they improved, open a
   PR that updates the README table and `docs/findings.md`. Use the kind of model that runs
   live (image size, training data), and write down which sittings were scored: the test set
   grows with every batch, so part of a change can come from that.

On the Jetson, PyTorch from `--index-url https://download.pytorch.org/whl/cpu` works in
the `et` env for tests, but a full run would take hours.
