# Assignment 2: Logistic Regression with a Neural Network Mindset

Team 5: Maria Camila Castaño Martinez, Diego Ivan Heredia Camacho, Emmanuel Moncada Alvarez.

**Question.** How well does logistic regression, built as a one-neuron network trained with gradient
descent, recognize cats in 64 × 64 pictures? And in the optional part, can the same model tell
fingerprints from other pictures, and how do the learning rate, the number of iterations, the
initialization and the preprocessing change the result?

**Answer.** On cat vs. non-cat the model reached 99.0% training and 70.0% test accuracy after 2,000
iterations (α = 0.005): it fits the 209 training pictures but generalizes poorly, as expected from a
linear classifier on raw pixels. On fingerprint vs. non-fingerprint (518 pictures) the same settings
gave 100% training and 100% test accuracy, because the task is much easier: fingerprints look alike
and the negatives are ordinary photos. Every learning rate and preprocessing we tried, every run
of 50 iterations or more, and every small initialization reached 99–100% test accuracy; they
differed in how fast the cost went down. The only setting that failed was a large random
initialization (σ = 1), which saturated the sigmoid: the cost became `nan` and test accuracy fell
to 94.2%.

## Task and data

| | |
|---|---|
| Cat data | Course data set: 209 training and 50 test RGB pictures, 64 × 64 × 3, labeled cat (1) or non-cat (0) |
| Fingerprint data | Positives: 259 SOCOFing fingerprints [2], one per person (259 people). Negatives: the 259 cat/non-cat pictures. All converted to grayscale, resized to 64 × 64 and copied to 3 channels, so color cannot give the class away |
| Fingerprint split | 80 / 20 per class: 414 training and 104 test pictures, both 50 / 50; seed 1 |
| Input | Each picture flattened to a vector of 12,288 values, divided by 255 |
| Model | ŷ = σ(wᵀx + b), cross-entropy cost, batch gradient descent, 12,289 parameters; written in NumPy (`propagate`, `optimize`, `predict`, `model`) |
| Hyperparameters | 2,000 iterations, α = 0.005, w = 0 and b = 0 at the start |
| Experiments (part 7) | α ∈ {10⁻⁴, 10⁻³, 0.005, 0.01, 0.05}; 10 to 4,000 iterations; five initializations; three preprocessings; a brightness-only baseline |
| Metric | Training and test accuracy; cost every 100 iterations |

## Results

Main runs (`results/summary.csv`; the cost is the last recorded one, at iteration 1,900):

| Data set | Train acc | Test acc | Cost |
|---|---|---|---|
| Cat vs. non-cat | 99.04% | 70.00% | 0.1409 |
| Fingerprint vs. non-fingerprint | 100.00% | 100.00% | 0.0043 |

![Cat learning curve](figures/cat_learning_curve.png)

Fingerprint experiments (`results/fingerprint_*.csv`; every run uses 2,000 iterations, α = 0.005,
zero initialization and division by 255 unless the row changes it):

| Learning rate | Train acc | Test acc | Cost |
|---|---|---|---|
| 0.0001 | 98.79% | 100.00% | 0.0915 |
| 0.001 | 100.00% | 100.00% | 0.0170 |
| 0.005 | 100.00% | 100.00% | 0.0043 |
| 0.01 | 100.00% | 100.00% | 0.0023 |
| 0.05 | 100.00% | 100.00% | 0.0002 |

| Iterations | 10 | 50 | 100 | 500 | 1,000 | 2,000 | 4,000 |
|---|---|---|---|---|---|---|---|
| Train acc | 96.14% | 98.79% | 99.52% | 100% | 100% | 100% | 100% |
| Test acc | 97.12% | 100% | 100% | 100% | 100% | 100% | 100% |

| Initialization | Train acc | Test acc | Initial cost | Final cost |
|---|---|---|---|---|
| Zeros | 100.00% | 100.00% | 0.693 | 0.0043 |
| Normal, σ = 0.01 | 100.00% | 99.04% | 0.997 | 0.0043 |
| Uniform [−0.05, 0.05] | 100.00% | 100.00% | 1.628 | 0.0043 |
| Xavier, σ = √(1/n) | 100.00% | 99.04% | 0.955 | 0.0043 |
| Normal, σ = 1 | 98.79% | 94.23% | 70.01 | `nan` |

| Preprocessing | Train acc | Test acc | Cost |
|---|---|---|---|
| Divide by 255 | 100.00% | 100.00% | 0.0043 |
| Center, then divide by 255 | 100.00% | 100.00% | 0.0022 |
| Standardize each pixel | 100.00% | 100.00% | 0.0002 |

Brightness-only baseline (mean pixel value, threshold 0.479 chosen on the training set): 76.81%
training and 78.85% test accuracy.

![Fingerprint examples](figures/fingerprint_examples.png)

What the experiments showed:

- The cat classifier overfits: a 29-point gap between training and test accuracy. Logistic
  regression can only draw a linear boundary in pixel space, and cats appear in many poses, sizes
  and backgrounds.
- The fingerprint task is close to linearly separable, so almost every setting reaches 100%. The
  experiments therefore differ in convergence speed, not in accuracy: a larger α, centering and
  standardization all reach a lower cost in the same 2,000 iterations.
- Initialization barely matters for a convex cost: all reasonable starts end at the same cost
  (0.0043), and zeros are fine because there are no hidden units whose symmetry must be broken. The
  scale still matters: with σ = 1 and 12,288 inputs, wᵀx starts in the hundreds, the sigmoid
  saturates at exactly 0 or 1 and log(0) makes the cost `nan`.
- The brightness baseline shows that the model uses more than overall brightness (≈ 78% vs. 100%).

## How to run

```bash
pip install -r requirements.txt
# put the data in data/datasets/ (see data/README.md)
python run.py               # cat classifier and fingerprint experiments, about 1-2 min
python run.py --part cat    # only the cat classifier
python -m pytest -q         # tests, a few seconds, no real data needed
```

`run.py` writes `results/summary.csv`, `results/costs.csv` (cost every 100 iterations of the two main
runs), one CSV per fingerprint experiment, and the six figures in `figures/`. All settings are in
`config.yaml`.

## Repository layout

```
Task 2/
├── README.md
├── config.yaml              # data paths and hyperparameters (values of the reported run)
├── run.py                   # one command: runs everything, writes tables and figures
├── requirements.txt
├── src/
│   ├── config.py            # reads config.yaml
│   ├── data.py              # load_dataset() (course), flattening, the fingerprint data set
│   ├── model.py             # sigmoid, initialize_with_zeros, propagate, optimize, predict, model
│   ├── experiments.py       # preprocessing, initializations, fit(), the four sweeps, brightness baseline
│   └── plots.py             # the notebook's figures
├── tests/                   # unit, regression (against the notebook) and smoke tests
├── data/                    # README with the download instructions (data are not versioned)
├── results/                 # tables of the reported run (CSV)
├── figures/                 # figures of the reported run (PNG)
└── notebooks/               # the submitted notebook, with explanations and outputs
```

The code in `src/` is the notebook's code split into modules, without changes to the logic. The
regression tests in `tests/test_regression_notebook.py` read the functions straight from the
notebook and check that `src/` gives exactly the same gradients, costs, parameters, predictions and
accuracies, and that the notebook's data cells and `src/data.py` pick the same fingerprints and
build the same training and test sets (on small fake files). The unit tests also check the expected
outputs printed in the notebook (`sigmoid`, `propagate`, `optimize`, `predict`). Changes: the file
paths are arguments instead of fixed strings, the H5 files are closed after reading, and
`preprocess()` and `initialize()` raise an error for an unknown option instead of returning `None`.

Running `python run.py` on the real data reproduces every number printed in the notebook.

## Limitations

- The negatives of the fingerprint task are easy (natural photos). Harder negatives (textures with
  parallel lines, pictures of hands, palm prints) would test whether the model really detects ridges.
- The SOCOFing images have a dark border on the right and bottom edges (visible in
  `figures/fingerprint_examples.png`) that photos do not have. A linear model could use it as a
  shortcut; we did not test this, for example by cropping the border.
- The fingerprints come from an optical scanner. Smartphone photos (other lighting, backgrounds, blur)
  would be much harder, and we did not collect any, so the optional capture conditions were not done.
- 104 test pictures: one error is about 1 point, so differences of 1% are not meaningful. There is
  no validation set; the settings were not tuned on the test set, but they were compared on it.

## References

[1] Ng, A. *Deep Learning Specialization*, Course 1: Neural Networks and Deep Learning, week 2
programming assignment. DeepLearning.AI / Coursera.

[2] Shehu, Y. I., Ruiz-Garcia, A., Palade, V., & James, A. (2018). Sokoto Coventry Fingerprint
Dataset. arXiv:1807.10609. https://www.kaggle.com/datasets/ruizgara/socofing

[3] Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward
neural networks. *AISTATS* (Xavier initialization).
