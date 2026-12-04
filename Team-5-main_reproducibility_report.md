# Reproducibility Assessment Report

## Repository

**Archive reviewed:** `Team-5-main.zip`  
**Assessment scope:** Entire repository, with detailed review of the most complete research experiment bundle: `Final_Project_Team-5/Final Project/`.  
**Assessment date:** 2026-12-03  
**Assessment standard:** A minimal reproducible experiment bundle should provide `README.md`, configuration, executable training and evaluation entry points, dependency specification, source code, results, figures, report material, and documentation of data, preprocessing, splits, model, optimization, seeds, hardware, evaluation, reproduction commands, and artifact storage.

---

## Executive Summary

The archive is a **coursework monorepo** containing several independent assignments and research exercises rather than a single experiment repository. Its root-level organization is therefore not directly compliant with the expected single-project structure. Reproducibility quality is heterogeneous across components:

- **Strongest component:** `Final_Project_Team-5/Final Project/` is a well-structured and substantially reproducible EEG–EMG multimodal learning study. It includes the expected experiment layout, explicit configuration, versioned dependencies, modular source code, tests, reported result tables, figures, a manuscript, and separate commands for result-only regeneration and full retraining.
- **Other relatively mature components:** Tasks 1, 2, 4, and 5; the GAN experiment; and the Transformer exercise provide varying combinations of README files, configuration, scripts, tests, figures, and results.
- **Weak or incomplete components:** Task 3, Task 7, DDPM, VAE, and VisualEmbeddings do not consistently provide all minimum experiment-bundle elements such as pinned dependencies, a complete README, a report folder, executable evaluation entry point, or documented storage/reproduction policy.

### Overall judgment

| Dimension | Rating | Interpretation |
|---|---:|---|
| Root-level repository reproducibility | **Partial** | Multiple independent projects are mixed at the root without a unified experiment index, environment, or execution protocol. |
| Final project reproducibility | **High** | Documentation and code organization are strong; full retraining is feasible after obtaining external data. |
| Exact environment recreation | **Moderate** | Several dependency files are pinned, but the root has no unified lockfile/container and some subprojects lack dependency manifests. |
| Results-only reproducibility | **High for final project** | Included CSV files and an explicit `--from-results` mode enable regeneration of final analyses without raw data or checkpoints. |
| Artifact/checkpoint reproducibility | **Moderate** | The storage policy is documented, but final-project checkpoints and cached intermediate artifacts are deliberately not included or archived externally. |
| Repository-wide compliance with a single minimal bundle | **Not met** | The archive must be reorganized or framed as a collection of self-contained subprojects. |

**Conclusion:** The final project is close to a complete reproducible research package, whereas the repository as a whole requires structural normalization and repository-wide metadata before it can be represented as one fully reproducible submission.

---

## 1. Repository Inventory and Scope

The archive contains independent directories for coursework and research experiments, including `Task 1`, `Task 2`, `Task 3`, `Task 4`, `Task 5`, `Task 7`, `DDPM`, `VAE_Assignment`, `VisualEmbeddings`, `gan`, `transformer_attention`, and `Final_Project_Team-5/Final Project/`.

This design introduces an ambiguity: the expected bundle layout assumes one experiment per repository, but the archive aggregates multiple experiments with differing data sources, environments, and execution models. The root `README.md` identifies the collection as coursework but does not provide an execution matrix that maps every subproject to its dependencies, datasets, commands, outputs, and reproducibility status.

### Implication

The archive should be handled in one of two ways:

1. **Preferred:** Split each major experiment into its own repository or submission package.
2. **Acceptable alternative:** Retain the monorepo but add a root reproducibility manifest and enforce a standard bundle contract in every subdirectory.

---

## 2. Detailed Assessment: Final EEG–EMG Project

### 2.1 Bundle Structure

The final project closely matches the required structure:

```text
Final_Project_Team-5/Final Project/
├── README.md
├── config.yaml
├── train.py
├── evaluate.py
├── requirements.txt
├── src/
├── tests/
├── data/README.md
├── results/
├── figures/
├── notebooks/
└── report/
```

The only minor departure from the requested layout is that `data/` and `notebooks/` are additionally present, which is beneficial rather than problematic. Training and evaluation are separated cleanly, and `src/` is modularized into data, cross-validation, models, training, metrics, robustness, and analysis stages.

### 2.2 Reproducibility Evidence Matrix

| Required item | Status | Evidence and assessment |
|---|---|---|
| Dataset source and version | **Complete** | The EEG-EMG-WristMotion dataset, Figshare DOI, version 3, license, file organization, subject range, exclusions, runs, sampling rate, and channels are documented. |
| Dataset availability | **Partial** | Raw data are intentionally excluded and download placement is documented. A download/verification script with checksums is not supplied. |
| Preprocessing and augmentation | **Complete** | EEG and EMG filtering, artifact rejection thresholds, window extraction, class construction, z-scoring, and `.npz` caching are described. No training augmentation is claimed. |
| Data split | **Complete** | Five-fold stratified group cross-validation by trial, internal validation allocation, seed, and test isolation are specified. |
| Architecture | **Complete** | EEGNet branches, fusion head, input tensor geometry, key layer parameters, frozen backbones, and parameter counts are described. |
| Parameter count | **Complete** | Counts are reported for an EEGNet backbone, a unimodal classifier, and the full fusion model. |
| Objective | **Complete** | BCE task loss, MU regularizer, target utilization, warm-up equation, and lambda sweep are documented. |
| Optimizer and schedule | **Complete** | Adam, learning rate, batch size, epoch caps, early stopping patience, and MU warm-up schedule are identified. |
| Training duration | **Complete** | Epoch limits are documented for unimodal pretraining and fusion; resumability is described. |
| Hardware and software | **Complete** | Operating system, CPU-only execution, processor family, Python version, and PyTorch version are documented. |
| Random seeds | **Complete** | Cross-validation, initialization, MU evaluation, and deterministic robustness-noise seed derivations are specified. |
| Evaluation protocol | **Complete** | Baselines, perturbation scenarios, repeated noise realizations, metrics, bootstrap confidence intervals, Wilcoxon tests, and Holm correction are specified. |
| Reproduction commands | **Complete** | Commands are supplied for dependency installation, result-only analysis, full training, full evaluation/export, tests, and partial runs. |
| Results and figures | **Complete** | Final CSV outputs and PNG/PDF figures are included. |
| Report | **Complete** | The `report/` directory contains manuscript and presentation assets. |
| Tests | **Complete** | Unit and smoke tests are included and documented as using synthetic data. |
| Storage policy | **Complete** | Versioned artifacts, excluded checkpoints/caches, generated paths, compression policy, and raw-data policy are documented. |

### 2.3 Notable Strengths

1. **Configuration-driven execution.** The reported configuration centralizes data paths, subject selection, folds, model dimensions, optimization parameters, MU regularization, robustness settings, output names, and cache behavior.
2. **Leakage-aware split definition.** The documentation explicitly prevents two windows from the same trial from crossing partition boundaries.
3. **Separation of expensive and lightweight reproduction modes.** `evaluate.py --stage all --from-results` reconstructs analysis products from committed result tables, while `train.py` performs full recomputation from raw data.
4. **Robustness protocol transparency.** Noise targets, variances, repetitions, band-limited perturbations, statistical procedures, and shared random realizations are specified.
5. **Automated verification focus.** The test description covers split leakage, regularization warm-up, MU bounds, deterministic noise, spectral properties, and an end-to-end smoke test.
6. **Explicit artifact policy.** Large result CSVs are compressed; raw data, checkpoints, cached preprocessing, and embeddings are separated from versioned deliverables.

### 2.4 Final-Project Gaps and Recommended Corrections

| Priority | Gap | Why it matters | Recommended correction |
|---|---|---|---|
| High | No automated dataset acquisition and integrity verification | Manual acquisition may yield an incomplete, changed, or incorrectly placed dataset. | Add `scripts/download_data.py` or `scripts/verify_data.py` that validates expected subjects, run files, sizes, and SHA-256 checksums where legally possible. |
| High | No archived checkpoint release or immutable artifact reference | `evaluate.py --stage verificar` and raw-model reuse require checkpoints that are not included. | Publish checkpoints and preprocessed/cached artifacts in a persistent archive; cite versioned identifiers and checksums in the README. If release is infeasible, state explicitly that checkpoint verification is unavailable from a fresh clone. |
| High | No environment lockfile or container | `requirements.txt` pins most packages, but exact binary builds and operating-system behavior may still vary. | Provide an `environment.yml` or a lockfile plus a Docker/Apptainer definition. Specify the intended PyTorch CPU wheel/index and supported operating systems. |
| Medium | Full-training computational budget is not quantified | A user cannot reliably plan compute time, disk space, memory, or checkpoint storage. | Document approximate CPU hours for the 43-subject × 5-fold × 8-lambda run, peak RAM, disk requirements, output size, and the expected number/size of checkpoints. |
| Medium | Dataset licensing/access assumptions are not operationalized | The README names the dataset license but does not provide a machine-checkable provenance record after download. | Save a `data/MANIFEST.md` or generated `data_manifest.json` containing source version, retrieval date, file inventory, hashes, and exclusion outcomes. |
| Medium | Result verification claim is not automated as a documented one-command gate | The repository states that 18 CSVs match the notebook, but users are not given a dedicated verification command or expected hash file. | Add `python verify_reproduction.py --results results/` or a pytest target that compares regenerated outputs against stored expected summaries/hashes with documented tolerances. |
| Medium | The README contains future-dated bibliographic metadata relative to the assessment date | The cited “MICAI 2026” item is listed as a 2027 publication; this requires bibliographic clarification for archival reproducibility. | Mark it as “forthcoming,” “accepted,” or replace it with a stable preprint/citation status. |
| Low | Language consistency | Documentation and code comments are primarily Spanish, while several technical artifact names are mixed-language. | Choose one primary documentation language for external users and maintain it consistently. This does not affect computational reproducibility. |
| Low | No explicit deterministic-algorithm policy | Seeds are well documented, but CPU/GPU deterministic settings and expected numerical tolerance are not stated. | Document `torch.use_deterministic_algorithms` policy, backend flags, tolerances, and expected variability across hardware. |

---

## 3. Repository-Wide Assessment

### 3.1 Strengths Across the Archive

- Several assignments use a consistent local pattern: README, `config.yaml`, `run.py`, `requirements.txt`, `src/`, `tests/`, `results/`, and `figures/`.
- Tasks 1, 2, 4, and 5 include configuration-driven execution and tests; Tasks 4 and 5 also document scientific data processing and EEG-related experiments.
- The GAN package includes a detailed README, configuration, multi-seed execution script, result analysis code, figures, result summaries, and explicit experimental regimes.
- The Transformer package includes source code, tests, benchmark code, and result artifacts.
- Several projects retain figures and tabular outputs, supporting result inspection even where full retraining is not immediately executable.

### 3.2 Cross-Repository Gaps

| Priority | Repository-wide gap | Affected areas | Required remediation |
|---|---|---|---|
| Critical | No canonical root experiment manifest | Entire archive | Add a root `EXPERIMENTS.md` or `experiments.yaml` listing each subproject, purpose, entry point, data source/version, environment file, reproducibility command, expected runtime, results directory, and status. |
| Critical | No unified root environment specification | Entire archive | Either supply a root environment manager strategy or make each subproject fully self-contained with pinned dependencies. Avoid relying on globally installed packages. |
| High | Inconsistent project contracts | DDPM, VAE, VisualEmbeddings, Task 3, Task 7, and others | Require every project to expose README, config, train/run, evaluate/analyze, dependency file, `src/`, `results/`, `figures/`, and report or an explicit “not applicable” statement. |
| High | Nested archive (`simclr_ssl.zip`) without integration documentation | Root archive | Explain whether it is source, data, or an external deliverable; extract it into a documented subproject or remove it from the submission. |
| High | Generated/cache artifacts are committed | Multiple directories include `__pycache__`, `.DS_Store`, and editor configuration | Remove generated platform/cache files, add root `.gitignore`, and ensure only intentional reproducibility artifacts are versioned. |
| High | Inconsistent dependency pinning | DDPM, VAE, VisualEmbeddings, GAN, Task 3, Task 7 | Add `requirements.txt` or `environment.yml` with Python version and pinned package versions to every executable project. |
| High | Inconsistent evaluation interfaces | Several projects only provide `run.py`, notebooks, or training scripts | Provide a dedicated `evaluate.py` or `analyze.py` for each research experiment, separating training from post-hoc evaluation. |
| Medium | No repository-level license and citation metadata | Root archive | Add `LICENSE`, `CITATION.cff`, authorship/contribution statement, and dataset/license notices for each component. |
| Medium | Limited platform portability | Shell scripts and commands are largely POSIX-oriented in some subprojects, while final project was reported on Windows | Provide platform-neutral Python launchers or PowerShell equivalents; document the supported platforms. |
| Medium | Notebook-centric components without a clear scripted mirror | Task 3 and Task 7 especially | Export stable scripts, pin environments, and define notebook execution order via `nbclient`, Papermill, or a Make target. |
| Medium | No standard artifact registry policy | Whole archive | Define what belongs in Git, Git LFS, external archives, or is regenerated; add checksums and version identifiers for released models/datasets/results. |

---

## 4. Component-Level Readiness Snapshot

| Component | Bundle maturity | Principal strengths | Principal gaps to complete reproducibility |
|---|---|---|---|
| Final Project | **High** | Full bundle, data/version documentation, configuration, tests, results-only reproduction, manuscript | Dataset verification, archived checkpoints, environment lock/container, resource estimates |
| Task 1 | **High for instructional exercise** | Config, deterministic synthetic data, requirements, tests, results, figures | No `evaluate.py` or report folder; suited to coursework rather than a full research release |
| Task 2 | **Moderate–High** | Config, requirements, tests, data documentation, result tables | External datasets not versioned; no download verification; lacks separate evaluation/report bundle |
| Task 3 | **Low** | Notebook and utility code | No README, config, requirements, results/figures structure, evaluation script, or tests bundle |
| Task 4 | **Moderate–High** | Config, requirements, tests, data README, scientific preprocessing description | External data verification and archival environment/container absent; no separate evaluation entry point |
| Task 5 | **Moderate–High** | Config, requirements, tests, results and figures | Same external-data/environment limitations as Task 4; no dedicated evaluation entry point |
| Task 7 | **Low** | Notebook and report PDF | No README, config, requirements, scripted training/evaluation, or reproducible results structure |
| DDPM | **Moderate** | README, training and sampling scripts, model/results artifacts | No pinned requirements/config/tests/report; model checkpoint lacks documented provenance and environment |
| VAE Assignment | **Moderate** | Config, training script, model/data modules, output plots | No dependency manifest, no robust README execution specification, no evaluation script, no report folder |
| VisualEmbeddings | **Moderate** | Base configuration, logs, results, sweep script, result metadata | No requirements/environment file, incomplete data acquisition provenance, notebook dependency, no report folder |
| GAN | **Moderate–High** | Detailed README, config, run-all script, multiseed analyses, figures | No requirements file or environment lock, dataset download workflow is Unix-centric, generated runs not included |
| Transformer Attention | **Moderate** | README, requirements, source, tests, benchmark/results | No train/evaluate distinction or report folder; appropriate for implementation benchmark rather than model-training study |

---

## 5. Minimum Remediation Plan

### Phase 1 — Make the monorepo intelligible

1. Add a root `EXPERIMENTS.md` and a machine-readable `experiments.yaml`.
2. Classify each directory as: fully reproducible experiment, instructional code, notebook-only submission, or archived artifact.
3. Remove cache/editor files and document nested archives.
4. Add root `LICENSE`, `CITATION.cff`, and contribution/authorship information.

### Phase 2 — Standardize every executable experiment

For each experiment, provide:

```text
project/
├── README.md
├── config.yaml or config.json
├── train.py or run.py
├── evaluate.py or analyze.py
├── requirements.txt or environment.yml
├── src/
├── tests/
├── results/
├── figures/
└── report/ or REPORT.md
```

Each README should explicitly identify the dataset source/version, preprocessing, data split, model and parameter count, objective, optimizer/schedule, batch size, training budget, hardware, seeds, metrics, commands, expected outputs, runtime, and artifact policy.

### Phase 3 — Strengthen the final project for archival release

1. Add a validated dataset acquisition/verification utility.
2. Archive trained checkpoints and caches externally with immutable version identifiers and hashes.
3. Add a lockfile/container and a hardware/resource budget table.
4. Add a one-command result verification tool comparing output summaries or hashes to the committed reference artifacts.
5. Add CI that runs the synthetic-data test suite and the results-only regeneration workflow.

---

## 6. Reproducibility Decision

### Can a reviewer reproduce the final project’s reported tables and figures without raw data?

**Yes.** The included result files plus `evaluate.py --stage all --from-results` are intended to regenerate final analysis products without raw data or model checkpoints.

### Can a reviewer fully retrain the final project from first principles?

**Mostly yes, subject to external dataset access and environment setup.** The training configuration, pipeline, data placement instructions, dependency list, and commands are present. Exact reproduction remains weaker because dataset download verification, archived checkpoints, a fully locked environment, and resource requirements are absent.

### Can a reviewer reproduce every experiment in the root archive from a fresh clone?

**No.** The root archive does not yet provide a unified reproducibility contract, and several subprojects lack required documentation, pinned environments, scripted entry points, or complete artifact policies.

---

## Final Assessment

The repository demonstrates strong engineering and documentation practices in its final EEG–EMG project, which should be regarded as the primary reproducible research deliverable. That project already satisfies most minimum reproducibility criteria and supports both full and result-only reproduction workflows.

However, the archive should not be presented as one complete reproducible repository until it is restructured as either a set of explicitly independent experiment packages or a standardized monorepo. The most consequential improvements are: a root experiment manifest, per-project pinned environments, automated data verification, persistent checkpoint/artifact archival, and reproducibility verification gates.
