# PulsePattern Live

Detects your activity from your phone's motion sensors, entirely in the browser. Open `index.html` over HTTPS (GitHub Pages, Netlify), strap the phone to the left side of your waist, calibrate (stand, then sit), and move.

## How it works

This is a separate, lightweight model, not the dashboard's SVM. It is trained on the raw inertial signals of UCI HAR (50 Hz, 128-sample windows), with the same feature code (`features.js`) used for training and in the browser.

- Walking, upstairs, downstairs: a small neural network (MLP).
- Standing, sitting, lying: phone tilt compared with your own calibration.

On the 9 held-out test subjects, the combined rule reaches about 91% accuracy (sitting recall 79%, standing 84%), after excluding the 4 sitting windows per subject used for calibration. The MLP alone reaches 94% on all six classes. Accuracy on a real phone has not been measured.

## Rebuild

Needs Node, Python with numpy and scikit-learn, and the UCI HAR `Inertial-Signals` files with `y_*.txt` and `subject_*.txt` beside that folder.

```bash
node extract.js <dataset-folder>
python train.py
python evaluate.py
python build.py   # writes index.html
```
