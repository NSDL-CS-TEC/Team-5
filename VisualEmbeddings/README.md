# SimCLR-style contrastive SSL on CIFAR-10

```bash
git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images data/cifar_imgs
python prepare_data.py data/cifar_imgs          # -> data/cifar10_{train,test}.npz
python check_loss.py                            # Appendix J check_infonce + NT-Xent brute-force check
python simclr.py --config configs/base.yaml     # one run; override keys with --set tau=0.5 batch_size=128 ...
./run_sweeps.sh                                 # all 22 runs (~2.5 h on 2 CPU cores)
jupyter nbconvert --execute --to notebook --inplace analysis.ipynb   # tables + figures/
```

- `simclr.py`: ResNet encoder + projection head, batched strong augmentations, NT-Xent, planted near-duplicate false negatives with optional oracle masking, kNN and linear-probe evaluation, gradient-norm / effective-negatives / alignment / uniformity logging.
- `configs/base.yaml`: base configuration (tau 0.2, B 256, 25 epochs).
- `results/summary.csv`: one row per run; `results/<run>/history.json` per-epoch logs.
- `figures/`: `acc_vs_tau.png`, `acc_vs_batch.png`, `false_negatives.png`, `dynamics_tau.png`.
- `note.pdf`: one-page interpretation.
