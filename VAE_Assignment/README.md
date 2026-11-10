# VAE_Fashion

Conv-VAE with a Bernoulli decoder, trained using 3 diff ways: plain ELBO, KL annealing and free bits. The goal is to read KL-per-dimension curves and samples as evidence of posterior collapse.

## Files

| File | What it does |
|---|---|
| `config.py` | All settings (`CONFIG`), paths, seed and device. Saves `config.json`. |
| `dataset.py` | Loads Fashion-MNIST; `prep()` binarises pixels for the Bernoulli decoder. |
| `model.py` | `ConvVAE` (encoder, reparameterization, decoder). |
| `losses.py` | KL per dimension, `check_gaussian_kl`, reconstruction loss, the three KL strategies. |
| `train.py` | Training loop and `main()`. Runs the KL check first, then trains and saves everything. |
| `diagnostics.py` | Evaluation and all plots, plus `summary.json`. |
| `NOTE.md` | The one-page note on the observed (lack of) collapse. |

## How to run

```bash
pip install torch torchvision matplotlib numpy
python train.py                 # all three modes (about 20 epochs each)
python train.py --epochs 5      # quick test
```

`train.py` prints `gaussian KL: OK` before training starts. If that assertion fails, do not submit. This was used from our professor's repository.

## Outputs

- `outputs/reconstructions/{baseline,anneal,freebits}.png`: inputs (top) vs reconstructions (bottom).
- `outputs/random_samples/{baseline,anneal,freebits}.png`: images decoded from z ~ N(0, I).
- `outputs/plots/kl_per_dimension.png`: KL per latent dimension (heatmap over epochs and final bars).
- `outputs/plots/training_curves.png`: test reconstruction loss, total KL and active dimensions.
- `outputs/plots/summary.json`: final numbers, including KL per dimension (written by `train.py`).

The figures currently in `outputs/` come from the executed notebook run (seed 0, 20 epochs). Running `train.py` overwrites them.
