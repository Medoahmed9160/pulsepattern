# PulsePattern Live

Detects your activity from your phone's motion sensors, entirely in the browser. Open `index.html` over HTTPS (GitHub Pages, Netlify), strap the phone to the left side of your waist, calibrate (stand, then sit), and move.

## How it works

This uses a linear SVM like the dashboard's best model, but it is a separate model, not the dashboard's. It is trained on the raw inertial signals of UCI HAR (50 Hz, 128-sample windows), with the same feature code (`features.js`) used for training and in the browser.

- Walking, upstairs, downstairs: a linear SVM (`C=1`, chosen with subject-aware `GroupKFold`).
- Standing, sitting, lying: phone tilt compared with your own calibration.

On the 9 held-out test subjects, the combined rule reaches about 90% accuracy (sitting recall 79%, standing 84%), after excluding the 4 sitting windows per subject used for calibration. The SVM alone reaches 93% on all six classes. Accuracy on a real phone has not been measured.

## Rebuild

Needs Node, Python with numpy and scikit-learn, and the UCI HAR `Inertial-Signals` files with `y_*.txt` and `subject_*.txt` beside that folder.

```bash
node extract.js <dataset-folder>
python train.py
python evaluate.py
python build.py   # writes index.html
```
