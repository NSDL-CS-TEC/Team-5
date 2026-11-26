# Data

The data are **not** included in the repository. Put them here with this layout:

```
data/datasets/
├── train_catvnoncat.h5        # 209 training pictures, 64 x 64 x 3, cat / non-cat
├── test_catvnoncat.h5         # 50 test pictures
└── SOCOFing/
    └── Real/                  # 6,000 .BMP fingerprints, e.g. 100__M_Left_index_finger.BMP
```

- **Cat / non-cat** (parts 1–6): the two H5 files of the *Logistic Regression with a Neural Network
  mindset* programming assignment of the Deep Learning Specialization (DeepLearning.AI, Coursera
  course 1, week 2). They come with the course notebook.
- **SOCOFing** (part 7): Sokoto Coventry Fingerprint Dataset, https://www.kaggle.com/datasets/ruizgara/socofing.
  Only the `Real/` folder is used. The file names start with the subject number (`<subject>__...`),
  which is how one fingerprint per person is sampled.

If the data are somewhere else, change the paths under `data:` in `config.yaml`. The notebook itself
reads `datasets/...` relative to the folder it runs in.
