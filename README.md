# E000044 — Does the equivalence of a ternary and a dense CNN replicate on SVHN? Replication of E000007 on a second dataset

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000044 |
| Techniques | absmean ternary weights (BitNet b1.58), replication on a second dataset (SVHN), independent tuning draws per arm, same-length tuning, equivalence test (TOST) |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Full pre-registered protocol (10 final seeds per precision, 12 independent trials x 3 tuning seeds per precision at the final length), with TOST equivalence at the +-1 pp margin of E000007 and an exploratory +-0.5 pp reading; spreads of 0.04 to 0.06 pp make the interval for the difference narrow (0.23 to 0.33 pp); Tests whether the central equivalence claim that every ternary experiment of this repository inherits depends on one dataset: it holds on SVHN too, and with the opposite sign (ternary 0.28 pp above dense), which marks the CIFAR-10 penalty of 0.7 pp as dataset-specific; Reuses the code, protocol and analysis of E000007 and E000048 with a new dataset loader only, so the comparison with CIFAR-10 changes the data and not the method / − One small CNN (0.36M parameters), one dataset (SVHN without the extra split), one length (30 epochs); the WHT-head arms of E000013 were not rerun, so nothing is said about them on SVHN; The selected ternary weight decay (0.099) lies at the upper edge of the search range (0.1), so the tuned ternary optimum may be limited by the range, and the 1 pp margin is loose when both networks reach about 96%; The 0.28 pp advantage of the ternary network is a small effect on a 26 032-image test set and one tuned configuration per precision; the regularisation reading (lower train accuracy) is a hypothesis, not tested |
| Potential benefits | Evidence that ternary-weight CNNs can cost no accuracy on a digit-recognition task, extending the CIFAR-10 equivalence of E000007 to a second dataset and suggesting that the small penalty on CIFAR-10 is dataset-dependent |
| Processing time | 02:24:18 |
| Conclusion | H1 is supported: on SVHN the absmean-ternary CNN is equivalent to the dense CNN within +-1 pp of test accuracy (TOST p = 2.5e-15, equivalence shown), the replication of the CIFAR-10 equivalence of E000007 on a second dataset. The ternary network is 0.28 pp [0.23, 0.33] ABOVE the dense one (95.93 +- 0.04% against 95.65 +- 0.06%, 10 seeds each, 90% interval [0.24, 0.32] inside +-0.5 pp), so on SVHN there is no penalty and the sign differs from the 0.7 pp penalty on CIFAR-10. The ternary network fits the training images less (97.5% against 98.5% on 5 000 training images), which suggests a regularising effect, not tested here. No run diverged (20 final runs). Limits: one small CNN, one dataset (SVHN without the extra split), 30 epochs; the selected ternary weight decay (0.099) sits at the upper edge of the search range (0.1), and the margin of 1 pp is loose at 96% accuracy, so the tighter exploratory reading (90% interval inside +-0.5 pp) matters; the WHT-head arms of E000013 were not rerun. |
| Concluded on | 2026-12-27 |
| Fields that may benefit | image classification, low-bit neural networks |
| Relevance at conclusion | 2.05 |
| Relevance at last commit | 2.05 |
| DOI (Zenodo) | [10.5281/zenodo.25693917](https://doi.org/10.5281/zenodo.25693917) (all versions); v1.0.0: [10.5281/zenodo.25693918](https://doi.org/10.5281/zenodo.25693918) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000044](https://huggingface.co/datasets/Vigomba/experimentsAI-E000044) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-27 · ERS at conclusion: 2.05 · ERS at last commit: 2.05 · Total processing time: 02:24:18 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-25 (replication) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000044` before the first tuning run.

## 1. Intention and hypothesis

E000007 found the absmean-ternary CNN within 1 pp of the dense CNN on CIFAR-10 (0.7 pp below, equivalent within 1 pp), and every later ternary experiment of this repository inherits that setting. One dataset is a weak basis: the penalty of low-bit weights could be smaller or larger on a task with a different structure. The two searches of 2026-12-26 found ternary networks reaching 97.37% on SVHN (with ternary activations, under another architecture and training) [1], a method that reports ternarized networks comparable to full precision on MNIST, CIFAR-100 and SVHN [2], and ternary ResNets matching full precision on CIFAR-10 [3]; none runs the same architecture and the same tuned training with and without ternary weights on SVHN with an equivalence test. This experiment does it, on the CNN of E000007.

- **Data and model:** SVHN (cropped digits; 73 257 training and 26 032 test images; the 'extra' split is not used), per-channel normalisation with the training mean and standard deviation, **random crop from the 4-pixel reflect-padded image without horizontal flip** (digits are not mirror-symmetric). The CNN of E000007 (conv 64-64-128-128 with batch norm and max-pooling, a 2-layer head of width 256, linear classifier; about 0.36 million parameters), AdamW with one-cycle schedule (15% warm-up), batch 256, bf16 autocast, 30 epochs. Precisions: `fp` (dense) and `absmean` (every layer except the first convolution and the classifier has ternary weights by the BitNet b1.58 absmean quantizer with a straight-through estimator, latent weights in fp32).
- **Tuning (equal budget per precision, same length as the final run):** 12 independent random-search trials per precision (own random stream; lr log-U[3e-4, 1e-2], weight decay log-U[1e-5, 0.1], head-initialization multiplier log-U[0.1, 3]), each trained with the 3 tuning seeds 1000 to 1002 for 30 epochs on a fixed hold-out of 5 000 images of the training split (68 257 for training), score = mean validation accuracy. 2 × 36 = 72 tuning runs.
- **Final runs:** 10 seeds per precision (0 to 9), 30 epochs on the full training split, test accuracy at the last epoch; a diverged run is scored 10.0 (chance) and counted; 20 runs. Train accuracy on 5 000 training images is recorded.
- **Confirmatory (one contrast):** Delta = mean test accuracy of the ternary network minus that of the dense network; equivalence within ±1.0 pp (the margin of E000007) by two one-sided Welch-Satterthwaite tests (TOST) at alpha 0.05. **H1** = both one-sided tests reject. This is the full protocol (10 seeds, 12 trials × 3 tuning seeds), not exploratory.
- **Exploratory (uncorrected):** whether the 90% interval of Delta lies inside ±0.5 pp (a tighter margin, relevant because SVHN accuracies are near 96% and ±1 pp is a loose criterion there), per-seed spread, train accuracy, divergences, seconds per run, selected learning rates, comparison of Delta with E000007's −0.7 pp on CIFAR-10 (different datasets, different tuning protocol, so not a statistical test).
- **Expectation written before the run:** both networks should reach about 95.5 to 96.5% and the penalty should be small, about 0.3 to 0.7 pp, so I expect H1 to be shown (the 90% interval of Delta narrower than ±0.3 pp with 10 seeds at a spread of about 0.15 pp); the tighter ±0.5 pp reading is about even odds.
- **Scope reduction from the queue entry:** the queue names a replication of E000007 and E000013 on SVHN; the WHT-head arms of E000013 are not rerun (scope kept to the E000007 claim, logged in the approval log).
- **Disclosure:** the analysis was tested on synthetic data; after the pre-registration commit and before any tuning or final run I ran a 2-epoch test of each of the 2 precisions with one fixed untuned configuration (validation accuracies at 2 epochs recorded in `logs/runs.jsonl`, not used for any decision); I know the E000007 results on CIFAR-10 (dense 89.64%, absmean 88.96%).
- **Literature (two real searches, 2026-12-26):** ternary CNNs on SVHN against full precision [1, 2, 3]; whether the quantization penalty depends on the dataset [2]; none gives an equal-tuning equivalence test for the same architecture on SVHN.

## 2. Methodology

### 2.1 Data
SVHN (cropped digits, `train_32x32.mat` and `test_32x32.mat`, about 240 MB and 85 MB), downloaded by torchvision on first use; the tuning hold-out is a fixed random 5 000 images of the training split (permutation seed 12345).

### 2.2 Models and schedule
As described above (`src/model.py`, `src/data.py`, `src/main.py`): AdamW, one-cycle schedule, batch 256, bf16 autocast, 30 epochs for both tuning and final runs.

### 2.3 Reproduce
```bash
cd experiments/E000044-svhn-ternary-cnn
uv sync --frozen && bash scripts/reproduce.sh
```
SVHN (about 325 MB) is downloaded by torchvision on first use.

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 20 final runs (10 seeds per precision), 0 diverged; 2 precisions x 12 trials x 3 tuning seeds = 72 tuning runs at 30 epochs; tuned configurations in `configs/best_*.yaml`.

### 3.1 Test accuracy and the confirmatory contrast

SVHN test accuracy (%), mean +- std over 10 seeds; train accuracy (%) on 5000 training images; seconds per run

| Precision | Test acc. | min / max | Train acc. | Train s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|
| fp | 95.65 +- 0.06 | 95.56 / 95.75 | 98.54 | 98 | 0 | 94.28 / 93.85 |
| absmean | 95.93 +- 0.04 | 95.88 / 96.00 | 97.49 | 100 | 0 | 94.29 / 93.76 |

Ternary minus dense (pp)

| Contrast | Estimate [95% CI] | 90% CI | TOST p (margin 1.0 pp) | Equivalent within +-1.0 pp? | 90% CI inside +-0.5 pp? (exploratory) |
|---|---|---|---|---|---|
| ternary - dense | +0.28 [+0.23, +0.33] | [+0.24, +0.32] | 2.488e-15 | yes | yes |

H1 (equivalence within +-1.0 pp shown by TOST at alpha 0.05): **supported**


**Reading by the pre-registered rule:** both one-sided tests reject (TOST p = 2.5e-15), so the ternary and dense CNN are **equivalent within +-1 pp** on SVHN and **H1 is supported**. The difference is +0.28 pp [0.23, 0.33] in favour of the ternary network, and its 90% interval [0.24, 0.32] lies inside the tighter exploratory margin of +-0.5 pp.

### 3.2 Exploratory comparisons (uncorrected)
- Train accuracy on 5 000 training images: 98.54% (dense) and 97.49% (ternary): the ternary network fits the training images less and generalises slightly better, which fits a regularising effect of the ternary weights; this is a reading, not a test.
- Selected configurations: dense lr 0.0052, weight decay 0.0062, head multiplier 0.34; ternary lr 0.0082, weight decay 0.099, head multiplier 0.55. The ternary weight decay sits at the upper edge of the search range (0.1).
- Tuning: best validation accuracy 94.28 (dense) and 94.29 (ternary); median over trials 93.85 and 93.76 (mean over the 3 tuning seeds); the hold-out of 5 000 images gives lower accuracy than the test split (about 94% against 96%; I did not investigate the reason).
- Seconds per run: 98 (dense) and 100 (ternary); the ternary quantization adds about 2%.
- Comparison with E000007 on CIFAR-10 (dense 89.64%, ternary 88.96%, Delta = -0.7 pp): a descriptive comparison only, since the datasets and the tuning protocols differ; on SVHN the sign is the opposite.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the order of the training batches and the random crop draws; the train/test split is the fixed SVHN split (there is no random split to vary), so the intervals do not cover other splits or datasets. The tuning seeds vary the same things on the fixed hold-out of 5 000 training images.
- **Tuning.** Each precision has its own 12 independent tuning draws (random-search trials) with 3 tuning seeds, at the same length as its final run (no proxy); with 12 trials the tuned optimum is noisy, and a 5 000-image validation hold-out has a binomial standard error of about 0.3 pp, so the choice of the best trial is partly noise for both precisions alike.
- **Ceiling.** SVHN accuracies near 96% leave little room: equivalence within 1 pp is a loose criterion here, and a small penalty can hide behind label noise and ambiguous digits; the exploratory ±0.5 pp reading is reported for that reason.
- **Scope.** One small CNN, one dataset (SVHN, without the 'extra' split), one training length (30 epochs); no claim about larger networks, other datasets or the WHT-head result of E000013.
- **Ternary scheme.** One scheme (absmean, first convolution and classifier in full precision, activations in bf16).
- **Threshold.** The 1.0 pp margin is the one of E000007; the point estimate with its interval is reported so that other margins can be read.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Results-time caveats.** The ternary weight decay selected by tuning lies at the upper edge of its range (0.1), so the ternary optimum may be limited by the range; with 12 trials the tuned optimum is noisy. The 1 pp margin is loose at 96% accuracy; the +-0.5 pp reading holds, but both are for one small CNN, one dataset and one length. The very small spreads (0.04 to 0.06 pp) come from a test set of 26 032 images and a fixed split.

### 3.5 Findings registered
- **F-199 (positive):** on SVHN the ternary CNN is equivalent to the dense CNN within +-1 pp (Delta = +0.28 pp [0.23, 0.33], TOST p = 2.5e-15; 90% interval inside +-0.5 pp), replicating the CIFAR-10 equivalence of E000007.
- **F-200 (positive, exploratory):** the ternary CNN is above the dense one on SVHN while fitting the training images less (97.49% against 98.54%); the opposite sign of the CIFAR-10 penalty; a regularising effect is a hypothesis, not tested.

## 4. Paper draft

**Abstract.** The accuracy cost of ternary weights could depend on the dataset. We replicated E000007 on SVHN: a small CNN trained from scratch with dense or absmean-ternary weights, each precision tuned with 12 independent trials of 3 tuning seeds at the final length of 30 epochs, then 10 final seeds. The ternary network reached 95.93 +- 0.04% against 95.65 +- 0.06% for the dense network, a difference of +0.28 pp [0.23, 0.33] (TOST equivalence within +-1 pp, p = 2.5e-15; the 90% interval lies inside +-0.5 pp). The pre-registered equivalence therefore replicates on a second dataset, with no penalty and a small advantage for the ternary network, against a 0.7 pp penalty on CIFAR-10. Scope is one small CNN, one dataset and 30 epochs.

**Discussion.** The pre-registered equivalence of E000007 holds on SVHN with a tight interval, and the sign is the opposite of the CIFAR-10 result: the ternary network is slightly better, not worse. Together with E000048 (the penalty on CIFAR-10 grows with the training length) this suggests that the cost of ternary weights depends on the data and the schedule, and that a small penalty is not a general property of this scheme. The lower train accuracy of the ternary network points to a regularising effect, which was not tested. The ternary weight decay at the edge of its range, the single small CNN and the loose 1 pp margin at 96% limit the claim, and the WHT-head verdicts were not retested.

**Conclusion.** On SVHN a small CNN with absmean-ternary weights is equivalent to the dense CNN within 1 pp of test accuracy (+0.28 pp [0.23, 0.33]), replicating the pre-registered claim on a second dataset.

## 5. Relevance score

Both dates: 2026-12-27. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1, so a replication of the repository's own finding on SVHN is 1.0; E: a confirmed equivalence scores 3 and the evidence is 10 seeds, a very small p, one dataset, loose margin and a ternary optimum at the range edge, so 3.0; R: "one-command reproduction, pinned environment" = 3, no clean-clone run, so 3.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3; a hint for one network and a digit task without deployment evidence is 1.5; C: "active topic" = 3, but SVHN is an old benchmark and the searches returned 2016 to 2018 papers, so 2.5). Hand computation: 0.25·1.0 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.5 + 0.10·2.5 = 0.250 + 0.750 + 0.450 + 0.125 + 0.225 + 0.250 = 2.050. ERS = **2.05** (N 1.0, E 3.0, R 3.0, T 1.25, A 1.5, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | The two 2026-12-27 searches (snippet level, run on 2026-12-26) found ternary and other low-bit networks reported on SVHN against full precision (GXNOR-Net, loss-aware quantization, trained ternary quantization), with other architectures, training and no equal-tuning control; the experiment is a replication of the repository's own finding on a second dataset with a known method, so little is new. |
| E evidence | 3.0 | Equivalence is confirmed by the pre-registered TOST (p = 2.5e-15) with 10 seeds per precision, 12 trials of 3 tuning seeds each and a 90% interval of [0.24, 0.32] pp, inside the +-0.5 pp exploratory margin as well; a confirmed equivalence (a negative for a difference) scores 3, and the evidence is one small CNN on one dataset, with the ternary weight decay at the edge of its range and a loose 1 pp margin at 96% accuracy. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit a0456caf); one-command script; SVHN downloads from the standard source; 02:24:18 of summed run time; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory experiment on a small CNN; no application. |
| A applicability | 1.5 | A small practical hint that ternary weights can be used for a small CNN on a digit task without an accuracy cost, on one network and one dataset and without deployment evidence (no latency or memory measurement), so it is a hint for a design, not a validated rule. |
| C timeliness | 2.5 | Low-bit networks are an active topic, but SVHN is an old benchmark and the searches returned 2016 to 2018 papers for it, so timeliness is moderate. |

Search queries: "ternary weight CNN SVHN accuracy compared to full precision same architecture quantized from scratch"; "does the accuracy cost of weight quantization depend on the dataset? low-bit CNN accuracy drop across CIFAR-10, SVHN and MNIST consistency".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000038 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |
| E000040 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.60 |
| E000041 | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| E000043 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.73 |
| **E000044 (this)** | 1.0 | 3.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.05 |

- WARN: R: sentence identical to E000038: "no clean-clone run and no third-party reproduction...."  [+4 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. GXNOR-Net: Training deep neural networks with ternary weights and activations without full-precision memory (arXiv:1705.09283).
2. Loss-aware Weight Quantization of Deep Networks (arXiv:1802.08635).
3. Trained Ternary Quantization (arXiv:1612.01064).
4. E000007 (this repository), parent.
5. E000048 (this repository), training script and equivalence test.
