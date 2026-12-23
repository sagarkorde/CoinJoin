# MixTrace — Experiment Log

Traceable record of every experimental milestone. Each row links an experiment
ID to the modification, data version, configuration, headline result, and the
Git commit that contains the code and outputs.

**Environment (fixed for all runs).** Python 3.10.10 · torch 2.7.1+cu128 ·
PyG 2.7.0 · scikit-learn 1.6.1 · numpy 1.26.4 · NVIDIA RTX 4060 Laptop (8 GB
VRAM) · 64 GB RAM (50 GB ceiling) · Windows 11.
Interpreter: `C:/Program Files/Python310/python.exe`.

**Data version.** Elliptic Data Set as distributed (203,769 nodes · 234,355
edges · 165 features · 49 time steps). Chronological split held fixed at
train = steps 1–34, validation = 35–41, test = 42–49.

| Split | Time steps | Nodes | Labelled | Illicit | Licit | Illicit rate |
|---|---|---|---|---|---|---|
| Train | 1–34 | 136,265 | 29,894 | 3,462 | 26,432 | 11.58 % |
| Val | 35–41 | 30,680 | 7,829 | 675 | 7,154 | 8.62 % |
| Test | 42–49 | 36,824 | 8,841 | 408 | 8,433 | 4.62 % |

---

## Experiments

| ID | Modification | Data / version | Configuration | Main result | Commit |
|---|---|---|---|---|---|
| E01 | Leakage audit of initial engineered features (INR, SPTI) | Elliptic raw CSVs | Directed-reverse BFS, cap 6, reproducing initial semantics | **Leak confirmed.** SPTI == 0 for 4,545/4,545 illicit and 0/42,019 licit nodes (precision 1.000); r = −0.9182 reproduced bit-identically. Zero cross-time-step edges, so strict train-only-seed variant is constant on val/test (SPTI ≡ 6, INR ≡ 0). Both features are unusable. | `93849b1` |
| E02 | Four-way feature ablation | Elliptic raw CSVs | RandomForest + HistGradientBoosting, 5 seeds, val-selected frozen threshold | **Leak quantified.** Base 165 features: F1 0.621 (RF) / 0.613 (HGB). Adding SPTI drives F1, PR-AUC and MCC to **1.0000** under both model families. INR adds +0.012 (RF) / +0.069 (HGB). Leakage-free tabular ceiling is F1 ~ 0.62. | `c7d07fd` |
| E03 | Label-free topological features as a replacement for the label-derived ones | Elliptic raw CSVs | 15 descriptors computed inside each node's own time-step subgraph; permutation verification; 5 seeds x 2 models | **Clean but uninformative (negative result).** All 15 features bit-identical under full label permutation; max \|r\| with label 0.1223 (vs 0.9182 for SPTI). Adding them to the 165 base features changes F1 by -0.004 (RF) / +0.001 (HGB). Topology alone: F1 0.03, ROC-AUC 0.38 - *below chance*, indicating the topology-label relation inverts between train and test periods. | `50c5a2e` |
| E04 | Per-time-step evaluation and protocol comparison | Elliptic raw CSVs | RandomForest, 165 base features, 5 seeds, frozen threshold | **Baseline validated; collapse localised.** Literature protocol (train 1-25, test 35-49) gives F1 0.7634, consistent with published Elliptic RF results, so the leakage-free baseline is sound. Per step: mean F1 0.8582 on steps 35-42 vs 0.0283 on steps 43-49; recall falls 0.789 to 0.000 at step 43 (dark-market shutdown). The initial test window 42-49 lies almost entirely inside the collapsed regime. | `68a2cb2` |
| E06 | Recover the undocumented `is_coinjoin_like` rule | Author corpus, 5,884,387 tx | Decision tree fitted to structural columns | **Rule recovered exactly.** Depth-3 tree reproduces the label with accuracy 1.00000000: `is_coinjoin_like == (input_count >= 4) AND (output_count >= 4)`. The label is a deterministic function of two columns that the initial DBSCAN detector also clusters on, confirming the circularity identified in the audit. | `8c88d51` |
| E07 | Reconstruct script types; test the Taproot premise | Author corpus, 5,884,387 tx | Parse `input/output_script_types` node descriptors | **Taproot premise overturned.** All six declared script flags are identically False for every row, so nothing could be confirmed through them. Parsing the descriptor columns shows P2TR is 24.10% of outputs; 2,494,168 tx (42.39%) touch Taproot, and 79,386 / 110,352 (71.94%) of label-positive CoinJoin-like candidates do. The corpus spans 2022-07 to 2025-07 and is post-Taproot throughout. | `8c88d51` |
| E08 | Non-circular CoinJoin screening: chronological split, frozen cluster map | Author corpus, 600k train / 300k test | DBSCAN eps 0.6 frozen positive-rate map; RandomForest reference; 5 seeds | **Circularity reproduced and measured past.** RF with the label's own input columns: F1 0.9978. RF column-disjoint: F1 0.9140. DBSCAN frozen, all columns: F1 0.4832 (close to the initial figure of 0.441). DBSCAN column-disjoint: F1 0.1649. | `e9924d4` |
| E08b | Leakage gradient: how far the screening label survives feature removal | Author corpus, 600k train / 300k test | RandomForest, 6 regimes of increasing strictness, 5 seeds | **Circularity is arithmetic, not incidental.** `total_input_value / avg_input_value` recovers `input_count` for 99.96 % of rows and the reconstructed rule matches the distributed label for **100.0000 %** of sampled transactions. F1 stays at 0.90-1.00 for every regime that retains an arithmetic route, then collapses to **0.2678** once the average-value columns are removed, and to 0.1592 with temporal columns alone. | `4a30376` |
| E05 | Main GNN experiment, leakage-free features, both DGI regimes | Elliptic raw CSVs, 165 distributed features | 20 seeds x 7 model/regime arms (140 runs), val-selected frozen threshold, model selection on validation PR-AUC | **Fusion helps its own architecture but is not the best model.** GraphSAGE 0.5467 > fusion-inductive 0.5197 > fusion-transductive 0.5186 > GCN 0.4997 > GAT-zero-DGI 0.4711 > GAT 0.4620. Fusion beats its own zero-DGI ablation by +0.06 F1 and halves cross-seed SD (0.030 vs 0.059). Inductive and transductive are indistinguishable. All GNNs trail the tabular baseline (0.6212). | `0638619` |
| E09 | Attribution and failure analysis | Elliptic, leakage-free features | Permutation importance (10 repeats) and integrated gradients (32 steps), primary seed | **Failure is a regime change, not diffuse decay.** Detected illicit transactions sit at mean time step 42.10, missed ones at 45.52, with missed cases scored 0.1882 against a 0.8292 threshold. False positives skew to hubs (mean degree 6.28 against 3.28). Tabular top-15 features are 15/15 local; graph top-15 is 9 local and 6 aggregated. | `3f70e49` |
| E10 | Uncertainty quantification | E05 outputs, Elliptic test split | 20-seed paired t-tests (df = 19) and 2,000-resample test-set bootstrap | **Two analyses, stated separately.** Seed level: GraphSAGE beats fusion (p = 0.0012); fusion beats every attention variant (p < 0.005); regimes indistinguishable (p = 0.8148). Bootstrap on the primary seed puts fusion ahead of GraphSAGE by 0.0430; intervals are ~0.09 wide, so sub-0.05 differences are not resolvable. The disagreement is reported and explained. | `3f70e49` |
| E11 | Computational cost on an idle device | Elliptic graph | Single process, refuses to run if another CUDA process is present | **The cheapest model is also the most accurate.** GraphSAGE: 8.1 s training, 947 MB peak, 29,570 params, 20.1 ms full-graph inference. Fusion: 73.1 s, 6,296 MB, 131,588 params, 78.7 ms. Attention dominates memory at ~6.3 GB against under 1 GB for the other encoders. | `3116c90` |
| E12 | Address-count columns and the Mixing Index | Author corpus, 5,884,387 tx | Parse address strings; compare against declared counts | **Third broken column family.** `input_address_count`, `output_address_count`, `total_addresses` sit at 1, 1, 2 for almost every row and agree with parsed addresses for only 54.34 %. MI from them is identically 0.5, label correlation 0.0031. Recomputed: mean 0.678, sd 1.402, max 250.5, skew 69.2; log1p cuts skew to 7.9 and raises label correlation to **0.541**. The reported 8.79 / 689.27 matches neither computation. | `499b4d5` |
| E13 | Training diagnostics regenerated, leakage-free | Elliptic, 165 features | DGI loss both regimes; supervised curves; t-SNE + linear probe | **Earlier embedding claim narrowed.** Illicit nodes form local concentrations, not distinct regions. Linear probe on the frozen representation: ROC-AUC **0.756 chronological** vs 0.939 random-split. Self-supervision does encode label-relevant structure without labels, but the in-distribution figure overstates transfer. | `499b4d5` |
| E14 | External CoinJoin ground truth, pilot | Author corpus + blockstream.info | Dumplings rules, 120 verified | **Route established.** 39/40 Whirlpool candidates confirmed, 7/20 Wasabi2, 0/40 random label-positive. | `5ebf686` |
| E14b | Verify every protocol-shaped candidate | Author corpus + mempool.space / blockstream.info | 6,209 transactions, Dumplings rules on real per-output values | **4,491 confirmed CoinJoins.** Whirlpool 3,839/4,137 (92.8 %), Wasabi2 652/1,522 (42.8 %), random label-positive 0/400. Screening label precision against confirmed CoinJoins: **4.07 %** (95 % upper bound 4.97 %) at near-total recall. | `f145205` |
| E15 | CoinJoin detection against externally confirmed labels | E14b labels + author corpus | Chronological split, 5 seeds, 3 learners, 4 feature regimes, rule baseline | **First validated detection result in the study.** Within Whirlpool candidates, a model on fee, size and timing alone reaches F1 0.9957 and MCC 0.9559, against F1 0.9663 and MCC 0.5823 for the strongest single rule. Within Wasabi2 candidates, F1 0.8491 at precision 1.000. Separation survives with every value and count column withheld, so it is not definitional. | `ed3fc76` |
| E16 | Uncertainty on the confirmed-label detection result | E14b labels + author corpus | 5,000-resample bootstrap, 5 seeds, paired against the rule baseline | **Headline survives.** Strict-regime MCC 0.9559, 95 % CI [0.9232, 0.9830]; rule baseline 0.5823 [0.4994, 0.6572]. Paired difference +0.3736 [+0.2969, +0.4567], p < 0.0001. Test split holds 1,035 transactions, only 102 of them negative; no resample was degenerate. | `e11ac23` |
| E17 | Strict-regime decomposition: does detection survive without the size family? | E14b labels + author corpus | E15 protocol; four nested feature regimes; 3 learners; 5 seeds | **Whirlpool is template recognition; WabiSabi is not.** Whirlpool: size columns alone MCC 0.9726; strict regime without size 0.2669. WabiSabi: withholding size raises MCC from 0.8030 to 0.9348 (HGB) and to 0.9638 (LR). | `19a0b95` |
| E18 | Representation controls for the frozen branch | Elliptic, 165 features | Inductive regime; parameter-matched, Gaussian-noise, row-permuted and untrained-encoder arms; 20 seeds | **Gain is structural, not learned.** Fused 0.5282 F1; untrained encoder 0.5232 (p = 0.51); permuted 0.4626, noise 0.4417, matched capacity 0.4467 (all p < 0.001). | `19a0b95` |
| E19 | Rolling-origin evaluation and the drift remedy | Elliptic, 165 features | Graph rebuilt at each origin 42-49; frozen vs recalibrated vs retrained; 5 seeds | **Retrain, do not rethreshold.** Post-shutdown F1: frozen 0.0755, recalibrated 0.0857 (p = 0.69), retrained 0.1611 (p = 0.032). Strict prospectivity costs nothing at step 42 (0.7921 vs 0.7825). | `19a0b95` |
| E20 | Determinism of the E15 split construction | E14b labels + author corpus | Five interpreter hash seeds; sorted identifiers and stable sort | **Random Forest rows depended on the hash seed** (MCC 0.8583-0.8704). Deterministic construction: Whirlpool strict RF MCC 0.8685; every HGB, LR and rule figure unchanged. Whirlpool rounds take 12 distinct virtual sizes. | `003af0c` |
| E21 | Detection bootstrap on the E20 split; transaction-version ablation | E14b labels; features rebuilt from the raw explorer responses | E16 bootstrap on E20 splits; WabiSabi strict regime without size, then also without `version`; 5 seeds | **Replaces E16 for the bootstrap table and corrects E17.** Whirlpool strict RF MCC 0.8685 [0.8136, 0.9162]; HGB 0.9559 [0.9232, 0.9831]. WabiSabi HGB falls from 0.9348 to 0.6317 without `version`. | `7c62ae9` |

---

## E01 — Leakage audit

**Question.** Do `illicit_neighbor_ratio` and `shortest_path_to_illicit` leak
validation/test labels or look-ahead graph information, and can either be
repaired?

**Method.** `research/experiments/exp01_leakage_audit.py` rebuilds both features
with the initial semantics (NetworkX `DiGraph`, reversed, multi-source BFS with
`cutoff = cap − 1`), then re-derives them under a strict protocol in which the
illicit seed set is restricted to training-period nodes.

**Findings.**

1. **SPTI is an exact label re-encoding.** Every illicit node is its own BFS
   source, so SPTI = 0 for all 4,545 illicit nodes and for no licit node. The
   decision rule "SPTI == 0 ⇒ illicit" has precision 1.000 on labelled data and
   applies to the test split, where the label is supposed to be unavailable.
   The initial design's r = −0.9182 is reproduced exactly, confirming that the
   audit targets the same computation.

2. **Excluding self-seeding does not repair it.** Distance to the nearest
   *other* illicit seed still correlates at r = −0.7269, because the remaining
   signal comes from validation and test labels of same-step neighbours.

3. **The Elliptic graph has no cross-time-step edges** (0 of 234,355). The graph
   is a disjoint union of 49 per-step snapshots.

4. **Consequently no leakage-free variant exists.** Restricting seeds to the
   training period leaves SPTI ≡ 6 (cap) and INR ≡ 0 on *every* validation and
   test node, because no path connects the training period to a later one. The
   features are not merely contaminated; they are structurally incapable of
   carrying test-time information.

**Decision.** Both features are removed from the model. E02 quantifies the
apparent performance they contributed, and label-free topological features are
developed as a defensible replacement.

---

## E02 — Four-way feature ablation

**Question.** How much apparent test performance do the contaminated features
contribute?

**Method.** `research/experiments/exp02_feature_ablation.py`. Chronological
split; scaler fitted on training nodes only; decision threshold maximises
validation F1 and is frozen before the test split is scored; five seeds per
cell; two model families so the result does not depend on one inductive bias.

**Results (test split, mean over 5 seeds).**

| Model | Feature set | F1 | Precision | Recall | PR-AUC | ROC-AUC | MCC |
|---|---|---|---|---|---|---|---|
| RandomForest | (i) base 165 | 0.6212 | 0.9231 | 0.4681 | 0.5431 | 0.8470 | 0.6470 |
| RandomForest | (ii) + INR | 0.6333 | 0.9388 | 0.4779 | 0.6158 | 0.8770 | 0.6599 |
| RandomForest | (iii) + SPTI | 0.9990 | 1.0000 | 0.9980 | 1.0000 | 1.0000 | 0.9990 |
| RandomForest | (iv) + both | 0.9953 | 1.0000 | 0.9907 | 1.0000 | 1.0000 | 0.9951 |
| HistGradientBoosting | (i) base 165 | 0.6126 | 0.8741 | 0.4716 | 0.5561 | 0.8650 | 0.6305 |
| HistGradientBoosting | (ii) + INR | 0.6811 | 0.9023 | 0.5475 | 0.6794 | 0.9103 | 0.6924 |
| HistGradientBoosting | (iii) + SPTI | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| HistGradientBoosting | (iv) + both | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Interpretation.** A perfect test score under two unrelated model families is
the signature of target leakage rather than of a strong feature. SPTI alone
saturates every metric; the model only has to learn the rule "SPTI == 0"
identified in E01. INR contributes a smaller but still illegitimate gain.

**Consequence.** The initial headline numbers are not
comparable to the literature and both features are removed. The
leakage-free ceiling for a strong tabular baseline on the 165 distributed
features is F1 ~ 0.62, which is the reference point every later experiment is
measured against.

---

## E03 — Label-free topological features

**Question.** Can the removed features be replaced by descriptors that are
leakage-free by construction, and do they carry legitimate signal?

**Method.** `research/src/features.py` computes 15 topological descriptors
(degree family, clustering, PageRank, k-core, triangles, neighbour-degree
statistics, component size, two-hop size, sampled betweenness, source/sink
indicators) inside each node's own time-step subgraph. Two independent
guarantees apply: no label of any split enters the computation, and no
cross-step edge exists for a path to traverse.

**Verification.** Every label in the dataset was permuted and all features
recomputed. All 15 are bit-identical (`atol = 0`), so the features are
mechanically proven label-independent. Maximum absolute correlation with the
target is 0.1223 (`topo_component_size`), against 0.9182 for the removed
SPTI. Compute cost: 47.6 s for all 203,769 nodes.

**Ablation (test split, mean over 5 seeds).**

| Model | Feature set | F1 | Precision | Recall | PR-AUC | ROC-AUC | MCC |
|---|---|---|---|---|---|---|---|
| RandomForest | base 165 | 0.6212 | 0.9231 | 0.4681 | 0.5431 | 0.8470 | 0.6470 |
| RandomForest | base + topological | 0.6173 | 0.9154 | 0.4657 | 0.5412 | 0.8441 | 0.6424 |
| RandomForest | topological only | 0.0280 | 0.0167 | 0.0868 | 0.0350 | 0.3778 | −0.0788 |
| HistGradientBoosting | base 165 | 0.6126 | 0.8741 | 0.4716 | 0.5561 | 0.8650 | 0.6305 |
| HistGradientBoosting | base + topological | 0.6133 | 0.8771 | 0.4716 | 0.5547 | 0.8643 | 0.6317 |
| HistGradientBoosting | topological only | 0.0380 | 0.0230 | 0.1103 | 0.0358 | 0.3994 | −0.0570 |

**Interpretation (negative result, reported as such).** The replacement
features are clean but do not help: they move F1 by less than half a point in
either direction. More informative is the topology-only row, where ROC-AUC
falls *below* 0.5 on the test split. A below-chance ranking means the
association between topology and illicit status present in the training period
is reversed in the test period. This is direct evidence of concept drift and
motivates E04.

**Decision.** The topological features are retained in the released code and
reported as a negative control, not promoted as a contribution. The study
claims no novel feature contribution on Elliptic.

---

## E04 — Temporal drift and the dark-market shock

**Question.** Is the leakage-free baseline weak, or is the evaluation window
unrepresentative? And how does performance behave across individual test time
steps?

**Method.** `research/experiments/exp04_temporal_drift.py`. The same Random
Forest is evaluated under two protocols. Protocol A is this study's split
(train 1–34, val 35–41, test 42–49). Protocol B reproduces the split used in
the Elliptic literature (train 1–34, test 35–49); because a threshold may
never be taken from the test split, the last portion of the training period is
held out for that purpose, giving train 1–25, val 26–34.

**Protocol comparison (5 seeds).**

| Protocol | F1 | Precision | Recall | PR-AUC | ROC-AUC | MCC | Test n |
|---|---|---|---|---|---|---|---|
| A — this study (test 42–49) | 0.6212 ± 0.0042 | 0.9231 | 0.4681 | 0.5431 | 0.8470 | 0.6470 | 8,841 |
| B — literature (test 35–49) | 0.7634 ± 0.0259 | 0.8114 | 0.7224 | 0.7813 | 0.9128 | 0.7498 | 16,670 |

Protocol B is consistent with the Random Forest figures reported for Elliptic
in the literature, which establishes that the leakage-free baseline is sound
and that the lower protocol-A number is a property of the evaluation window.

**Per-time-step test performance (protocol B).**

| Step | Nodes | Illicit | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|---|
| 35 | 1,341 | 182 | 0.9566 | 0.9465 | 0.9670 | 0.9956 |
| 36 | 1,708 | 33 | 0.7991 | 0.6691 | 1.0000 | 0.9998 |
| 37 | 498 | 40 | 0.7666 | 0.9926 | 0.6250 | 0.9156 |
| 38 | 756 | 111 | 0.9210 | 0.9401 | 0.9027 | 0.9637 |
| 39 | 1,183 | 81 | 0.8876 | 0.8540 | 0.9259 | 0.9876 |
| 40 | 1,211 | 112 | 0.7388 | 0.8466 | 0.6571 | 0.8922 |
| 41 | 1,132 | 116 | 0.9425 | 0.9546 | 0.9310 | 0.9829 |
| 42 | 2,154 | 239 | 0.8535 | 0.9298 | 0.7891 | 0.9529 |
| **43** | 1,370 | 24 | **0.0000** | 0.0000 | **0.0000** | 0.7909 |
| 44 | 1,591 | 24 | 0.0316 | 0.0269 | 0.0417 | 0.6852 |
| 45 | 1,221 | 5 | 0.0000 | 0.0000 | 0.0000 | 0.6392 |
| 46 | 712 | 2 | 0.1362 | 0.0810 | 0.5000 | 0.8645 |
| 47 | 846 | 22 | 0.0000 | 0.0000 | 0.0000 | 0.5727 |
| 48 | 471 | 36 | 0.0000 | 0.0000 | 0.0000 | 0.6975 |
| 49 | 476 | 56 | 0.0303 | 0.1055 | 0.0179 | 0.7032 |

**Interpretation.** Performance is bimodal, not gradually degrading. Through
step 42 the model is strong (mean F1 0.8582). At step 43 recall falls from
0.789 to 0.000 and never recovers (mean F1 0.0283 thereafter). This is the
dark-market shutdown documented in the Elliptic literature: the illicit
population after the shock is generated by a different process from the one
the model was fitted to. ROC-AUC stays well above chance (0.57–0.86) while F1
is zero, showing the ranking retains some signal but the calibrated operating
point transfers not at all.

**Consequences.**

1. Pooled test metrics over steps 42–49 are dominated by a regime in which the
   training distribution no longer holds. Any single aggregate number for this
   window conceals a total collapse and must be reported per step.
2. This explains the appeal of the leaked feature. After step 43 nothing
   learned from the training period still works, so a feature that re-encodes
   the label is the only thing that keeps the metric high. Leakage and drift
   are the same story told twice.
3. Threshold transfer, not ranking, is the dominant failure mode. A forensic
   deployment would need recalibration rather than retraining alone.

---

## E06 — The CoinJoin label rule

**Question.** What rule produced `is_coinjoin_like`, and does it share
variables with the detector evaluated against it?

**Method.** The rule was never documented, so it was recovered empirically:
decision trees of increasing depth were fitted to predict the label from 34
structural and behavioural columns over all 5,884,387 transactions.

**Result.** A depth-3 tree reproduces the label with training accuracy
`1.00000000`. Read off the tree, and verified directly against the column:

```
is_coinjoin_like  ==  (input_count >= 4) AND (output_count >= 4)
```

The equality holds for every one of the 5,884,387 rows. Positive rate 1.88 %
(110,352 transactions).

**Interpretation.** The label is a deterministic threshold on two count
variables, and those same two variables are among the structural features the
initial DBSCAN detector clusters on. The initial experiment therefore measured
how well clustering recovers a two-variable threshold rule, not how well it
detects CoinJoin transactions. This confirms the circularity
mechanically.

A further defect: `value_concentration_ratio`, one of the clustering features,
is degenerate. Its median, 25th and 75th percentiles are all exactly 1.0
(mean 0.99984, sd 0.0126), so it carries almost no information.

**Decision.** The label cannot be called ground truth. The rule must be
stated explicitly, and the clustering experiment must be rebuilt
against a target that does not share its inputs.

---

## E07 — Script types and the Taproot claim

**Question.** Does the corpus really contain no confirmed P2TR transactions?

**Why it matters.** Read through the script-type flags it does not, and the
initial design therefore used multi-input P2WPKH as a Taproot proxy, which
would be a substantial limitation for a study of modern CoinJoin detection.

**Finding.** The premise is an artefact of broken columns. All six declared
script-type booleans (`has_p2pk`, `has_p2pkh`, `has_p2sh`, `has_p2wpkh`,
`has_p2wsh`, `has_taproot`) are identically `False` for all 5,884,387 rows, so
no script type could ever be confirmed through them. The node-reported
descriptors in `input_script_types` / `output_script_types` carry the real
information.

**Reconstructed composition (output side).**

| Script type | Share of outputs |
|---|---|
| P2WPKH | 38.66 % |
| **P2TR (Taproot)** | **24.10 %** |
| P2SH | 15.61 % |
| P2PKH | 12.39 % |
| OP_RETURN | 6.84 % |
| P2WSH | 2.25 % |
| bare multisig | 0.15 % |

| Quantity | Value |
|---|---|
| Transactions touching Taproot (either side) | 2,494,168 (42.39 %) |
| Label-positive CoinJoin-like candidates | 110,352 |
| …of those, touching Taproot | 79,386 (**71.94 %**) |
| Corpus time range | 2022-07-13 → 2025-07-01 |

**Interpretation.** The corpus is not pre-Taproot and contains no proxy
problem. It begins eight months after Taproot activation, is roughly a quarter
Taproot by output, and nearly three quarters of its CoinJoin-like candidates
involve a Taproot script. The initial limitation was a data-processing defect
misread as a property of the blockchain.

**Consequence.** Rather than resting on a proxy, the study can support its
Taproot claims with direct evidence. This turns what would have been the
largest limitation into a genuine contribution:
script-aware CoinJoin analysis on a modern, majority-post-Taproot corpus.

---

## E08 — Non-circular CoinJoin screening

**Question.** What does the structural screening module achieve once the
cluster-to-class map is frozen on training data and the evaluation is
chronologically separated?

**Corrections applied.**

1. *Chronological split.* The initial design had no temporal separation. The corpus is
   dense from 2022-07 to 2024-09, so the split is train up to 2023-12,
   validate to 2024-04, test from 2024-05, giving 600,000 training and 300,000
   test transactions at a 1.18 % positive rate.
2. *Frozen cluster map.* Clusters are fitted on training rows
   only, each cluster is scored by its training positive rate, the cut-off is
   selected on validation and frozen, and test rows are assigned by nearest
   fitted centroid without contributing to the map.
3. *Scoring rule.* The initial design used majority vote per cluster. Under a 1–2 %
   positive class majority vote makes almost every cluster negative, which
   reflects the imbalance rather than the clustering, so a validation-selected
   threshold on the cluster positive rate is used instead.

**Results (test split, mean over 5 seeds).**

| Method | Feature regime | F1 | Precision | Recall | FPR | FNR | MCC |
|---|---|---|---|---|---|---|---|
| RandomForest | all columns | 0.9978 | 1.0000 | 0.9955 | 0.0000 | 0.0045 | 0.9977 |
| RandomForest | column-disjoint | 0.9140 | 0.9167 | 0.9114 | 0.0010 | 0.0886 | 0.9130 |
| DBSCAN (frozen) | all columns | 0.4832 | 0.3997 | 0.6109 | 0.0110 | 0.3891 | 0.4868 |
| DBSCAN (frozen) | column-disjoint | 0.1649 | 0.1156 | 0.6725 | 0.0879 | 0.3275 | 0.2296 |

**Interpretation.** With the label's own input columns present, a supervised
learner reaches F1 0.9978, which is simply the learner recovering the
threshold rule identified in E06. The frozen DBSCAN figure of 0.4832 is close
to the initial design's 0.441, so that number is reproduced under a
corrected protocol; it is a conservative operating point, not superior
detection. The column-disjoint regime appeared at first to show genuine
residual signal at F1 0.9140. E08b shows that it does not.

---

## E08b — The leakage gradient

**Question.** E08 removed the columns the screening label is computed from and
a supervised learner still reached F1 0.914. Is that residual signal genuine
detection, or does the label survive through a proxy?

**Finding: two arithmetic routes back to the label.**

*Route 1, serialised size.* A Bitcoin transaction's size is an affine function
of its input and output counts. Regressing the counts on the size family
recovers the protocol constants directly:

| Target | Fit | R² |
|---|---|---|
| `vsize` | 20.5 + 90.75·n_in + 35.15·n_out | 0.817 |
| `weight` | 80.4 + 363.00·n_in + 140.58·n_out | 0.817 |
| `size` | 71.3 + 163.62·n_in + 36.32·n_out | 0.595 |

`weight` is exactly four times `vsize`, as the consensus rule requires.

*Route 2, value averages.* `avg_input_value` is `total_input_value` divided by
`input_count`, so the quotient of the two columns returns the count itself.
Measured over 500,000 sampled transactions:

| Quantity | Result |
|---|---|
| `total_input_value / avg_input_value` recovers `input_count` | 99.96 % of rows |
| `total_output_value / avg_output_value` recovers `output_count` | 99.98 % of rows |
| Rule rebuilt from those quotients vs the distributed label | **100.0000 % agreement** |

**Gradient (test split, mean over 5 seeds).**

| Regime | Features | F1 | Precision | Recall | PR-AUC | ROC-AUC | MCC |
|---|---|---|---|---|---|---|---|
| A all columns | 31 | 0.9977 | 1.0000 | 0.9954 | 1.0000 | 1.0000 | 0.9977 |
| B column-disjoint | 18 | 0.9122 | 0.9145 | 0.9099 | 0.9729 | 0.9991 | 0.9111 |
| C size-free | 14 | 0.9085 | 0.9431 | 0.8764 | 0.9702 | 0.9994 | 0.9081 |
| D value and temporal | 12 | 0.8991 | 0.8908 | 0.9075 | 0.9684 | 0.9994 | 0.8979 |
| **E no averages** | 10 | **0.2678** | 0.3056 | 0.2390 | 0.2065 | 0.9243 | 0.2624 |
| F temporal only | 7 | 0.1592 | 0.0889 | 0.7616 | 0.0819 | 0.8900 | 0.2394 |

**Interpretation.** Performance is flat at 0.90 or above across every regime
that retains an arithmetic path to the counts, and falls by 63 points the
moment the average-value columns are removed. The cliff sits exactly where the
division route closes, which identifies the mechanism rather than merely
suggesting one. Regimes A to D therefore do not measure detection; they measure
reconstruction of a threshold rule.

**Consequence.** The author-curated corpus cannot support a
non-circular benchmark for structural CoinJoin screening, because the label is
a deterministic function of two counts that nearly every remaining column
encodes. The honest residual figure, once every identified route is closed, is
F1 0.2678. The screening module is reported as a characterisation study against
a stated heuristic target, and the gradient itself is reported as a
transferable diagnostic: a metric that stays flat as features are removed and
then falls off a cliff localises the leak to the columns removed at the cliff.

---

## Incident note: duplicate E05 process (2026-09-27)

A first attempt to launch E05 in the background used a `nohup ... &` form that
the task runner reported as failed. The shell reported failure only because a
subsequent `ls` ran in a different working directory; the detached Python
process itself survived and continued running.

A second, intentional launch was then started. Both processes ran the same
script against the same output paths for roughly 67 minutes, sharing one GPU.
The duplicate (PID 5420, started 00:36:55) was identified through its command
line and terminated; the intended run (PID 26444, started 00:37:30) was allowed
to finish.

**Effect on results.** None on correctness. Both processes write their CSV and
JSON outputs only after all seeds complete, so only the surviving process wrote
them. The per-seed score arrays written during the run are produced from fixed
seeds under the same configuration.

**Effect on measurements.** The per-model wall-clock timings and peak-memory
figures recorded inside E05 are contaminated for every seed that ran during the
overlap, because two processes contended for the same device. Those figures are
therefore **not reported**. Computational cost is measured separately in E11,
which runs a single process on an idle device and refuses to start if any other
CUDA process is detected.

---

## E05 — Main GNN experiment

**Question.** With the leaked features removed, how do the graph models
compare, does the frozen self-supervised representation help, and does the
transductive pre-training regime account for any of the result?

**Protocol.** 165 distributed Elliptic features only. Chronological split.
Scaler statistics from labelled training nodes only. Model selection on
validation PR-AUC. Decision threshold selected on validation and frozen before
the test split is scored. Twenty seeds per arm, 140 runs in total. The no-DGI
ablation is trained from scratch with the fused slot zeroed from the first
epoch, not ablated at inference.

**Results (test split, mean over 20 seeds).**

| Model | DGI regime | F1 | SD | Precision | Recall | PR-AUC | ROC-AUC | MCC |
|---|---|---|---|---|---|---|---|---|
| **GraphSAGE** | n/a | **0.5467** | 0.0123 | 0.7686 | 0.4257 | 0.4985 | 0.8533 | 0.5569 |
| Fusion | inductive | 0.5197 | 0.0303 | 0.7290 | 0.4064 | 0.4943 | 0.8505 | 0.5275 |
| Fusion | transductive | 0.5186 | 0.0296 | 0.7168 | 0.4091 | 0.4917 | 0.8503 | 0.5243 |
| GCN | n/a | 0.4997 | 0.0195 | 0.7549 | 0.3748 | 0.4839 | 0.8358 | 0.5165 |
| GAT, zero DGI | transductive | 0.4711 | 0.0593 | 0.5812 | 0.4069 | 0.4568 | 0.8221 | 0.4610 |
| GAT | n/a | 0.4620 | 0.0253 | 0.6015 | 0.3805 | 0.4517 | 0.8314 | 0.4564 |
| GAT, zero DGI | inductive | 0.4568 | 0.0594 | 0.5486 | 0.4048 | 0.4473 | 0.8226 | 0.4438 |

**Findings.**

1. *The frozen self-supervised representation helps the architecture it is
   fused into.* Fusion exceeds its own zero-DGI ablation by 0.049 to 0.063 F1
   and halves the cross-seed standard deviation, 0.0303 against 0.0594. The
   initial stability claim therefore survives the correction, restated against
   the proper ablation.

2. *The fused model is nevertheless not the best model.* GraphSAGE reaches
   0.5467 with 29,570 parameters, against 131,588 for the fusion model, and
   with the lowest variance of any arm. The initial view that self-supervised
   pre-training is the primary performance driver is not supported; it gives
   way to the narrower claim that it improves the GAT arm specifically.

3. *The transductive regime does not account for the result.* Inductive and
   transductive fusion differ by 0.0011 F1, well inside one standard deviation.
   Restricting pre-training to the training-period subgraph costs essentially
   nothing: the reported gain is not an artefact of
   letting the encoder observe later nodes.

4. *Every graph model trails the tabular baseline.* The best GNN reaches
   0.5467 against 0.6212 for a Random Forest on the same features. Conclusions
   about model ordering are scoped to this benchmark and this evaluation window.

**Timings not reported.** The per-model wall-clock and peak-memory figures in
this run are contaminated by a duplicate process that shared the GPU for part
of it, as recorded in the incident note. Computational cost is measured in E11.

---

## E09 — Attribution and failure analysis

**Question.** Which features do the leakage-free models rely on, and what
characterises the cases they get wrong?

**Method.** Permutation importance on the tabular reference, shuffling each of
the 165 features in turn on the test split over ten repetitions and measuring
the loss in average precision. Integrated gradients for the fused graph model
with respect to node features, all-zero baseline, 32 steps, averaged over 400
sampled test nodes.

**Feature reliance.** Read against the documented Elliptic layout, which
separates local transaction attributes from aggregated neighbourhood features,
the two families behave differently. All fifteen of the tabular model's most
important features are local. The graph model splits nine local against six
aggregated. Five features appear in both top-fifteen lists. The graph model
distributes part of its reliance onto neighbourhood summaries, and still scores
lower, which is consistent with E03: the neighbourhood signal in this benchmark
is weaker than the local signal.

**Failure profile (fused model, threshold 0.8292).**

| Outcome | Count | Mean time step | Mean degree | Mean score |
|---|---|---|---|---|
| True positive | 182 | 42.10 | 2.29 | 0.9724 |
| False negative | 226 | 45.52 | 1.81 | 0.1882 |
| False positive | 109 | 44.00 | 6.28 | 0.9023 |
| True negative | 8,324 | 44.45 | 3.28 | 0.0803 |

**Interpretation.** The errors are distributed in time. Correctly detected
illicit transactions sit at mean step 42.10 and missed ones at 45.52, so the
model finds illicit activity before the shock of E04 and misses it afterwards.
Missed cases are scored 0.1882, far below the threshold rather than marginally
under it, so they are confident errors and no threshold adjustment recovers
them. False positives skew toward hubs, mean degree 6.28 against 3.28, an
intelligible consequence of message passing that argues for a higher evidential
bar on well-connected transactions in operational use.

---

## E10 — Uncertainty quantification

**Question.** What do repeated seeds establish, what does test-set resampling
establish, and do the two agree?

**Seed level (20 seeds, df = 19, against inductive fusion).**

| Compared arm | Mean F1 | Difference | t | p |
|---|---|---|---|---|
| GraphSAGE | 0.5467 | −0.0270 | −3.799 | 0.0012 |
| Fusion, transductive | 0.5186 | +0.0011 | 0.238 | 0.8148 |
| GCN | 0.4997 | +0.0200 | 2.654 | 0.0157 |
| GAT, zeroed, transductive | 0.4711 | +0.0486 | 3.261 | 0.0041 |
| GAT | 0.4620 | +0.0577 | 6.075 | 0.0000 |
| GAT, zeroed, inductive | 0.4568 | +0.0629 | 4.354 | 0.0003 |

**Test-set bootstrap (2,000 resamples, primary seed).** Percentile intervals
span roughly 0.09 F1 for every system, so differences below about 0.05 are not
resolvable on a test split of 8,841 labelled nodes. Fusion is placed above
GraphSAGE by 0.0430 with an interval excluding zero.

**The two disagree, and both are reported.** The bootstrap describes one
trained model across test samples; the paired test averages over twenty
training runs. The primary seed happens to favour fusion and twenty seeds do
not. The twenty-seed result is taken as the conclusion, since the question is
whether an architecture is better in general. This is itself a demonstration of
the single-run hazard.

**Bug found and fixed.** E05 wrote the string `n/a` for models with no DGI
regime. That value is in the pandas default NA list, so reading the CSV back
produced NaN and `groupby` silently dropped those rows: GraphSAGE, GCN and GAT
were missing from the first seed-level table. The reader now disables default
NA conversion, and E05 writes a non-NA sentinel.

---

## E11 — Computational cost

Measured with a single process on an idle device. The benchmark refuses to
start if any other process holds the accelerator, because contention
invalidated the timings recorded inside E05.

| Component | Train (s) | Epochs | Peak (MB) | Params | Inference (ms) |
|---|---|---|---|---|---|
| DGI, transductive | 25.36 | 200 | 1,688.5 | 54,272 | n/a |
| DGI, inductive | 15.05 | 200 | 1,312.3 | 54,272 | n/a |
| Fusion | 73.13 | 229 | 6,296.4 | 131,588 | 78.67 |
| GAT, zeroed | 15.46 | 49 | 6,298.0 | 123,396 | 76.66 |
| GAT | 38.41 | 124 | 6,298.3 | 119,106 | 75.80 |
| GCN | 9.99 | 217 | 962.2 | 14,914 | 14.14 |
| GraphSAGE | 8.12 | 152 | 946.8 | 29,570 | 20.13 |

Graph construction over 203,769 nodes and 468,710 directed edges takes 0.47 s.
Inference is a full-graph forward pass, averaged over twenty repetitions after
warm-up.

**Two points for deployment.** Attention dominates memory: the three
attention-based arms each hold about 6.3 GB at peak against under 1 GB for the
convolutional and sampling-based encoders, because per-edge coefficients must
be materialised across all 468,710 directed edges. On an 8 GB device that
leaves little headroom and a larger graph would require neighbourhood sampling.
And the cheapest model is also the most accurate: GraphSAGE trains in 8.12 s
and answers a full-graph query in 20.13 ms, against 73.13 s and 78.67 ms for a
fused model that scores lower.

---

## E12 — Address-count columns and the Mixing Index

**Question.** How should the outliers implied by an initial Mixing Index
summary of mean 8.79 and standard deviation 689.27 be handled?

**Finding.** The premise was wrong in a way that matters more than the
question. The columns naming the input and output address sets count elements
of a one-element array holding a semicolon-joined string, not distinct
addresses, so they sit at 1, 1 and 2 for almost every transaction and agree
with the parsed address lists for only 54.34 % of rows.

| Quantity | Declared columns | Parsed addresses |
|---|---|---|
| Mean output addresses | 1.00 | 2.39 |
| Max output addresses | 1 | 3,199 |
| Mixing Index mean | 0.4998 | 0.678 |
| Mixing Index sd | 0.0111 | 1.402 |
| Mixing Index max | 0.5 | 250.5 |
| Correlation with label | 0.0031 | 0.274 |
| Correlation, log1p | 0.0031 | **0.541** |

**Decision.** The statistic is used under a log(1+x) transform, which reduces
skewness from 69.2 to 7.9 and raises label correlation to 0.541. Winsorising
at the 99.9th percentile is reported but not used, since it discards the
high-multiplicity transactions of forensic interest. The initial summary
figures match neither computation and are discarded.

This is the third column family in this corpus found to misreport its own
contents, after the six script-type booleans of E07 and the degenerate
`value_concentration_ratio` of E06.

---

## E13 — Training diagnostics regenerated

**Question.** Three diagnostic figures came from the initial run. One carried a
substantive claim: that illicit nodes occupy geometrically distinct regions of
the self-supervised embedding before any label is used. With a
label-re-encoding feature in the input, that separation could have been an
artefact.

**Method.** All three regenerated on the 165 distributed features alone.
Because a projection cannot settle a separability question, a linear probe is
fitted on the frozen representation, under two splits.

| Probe | ROC-AUC | What it measures |
|---|---|---|
| Random five-fold | 0.939 | In-distribution separability, mixes periods |
| Chronological | **0.756** | Transfer from training period to test period |

**Interpretation.** The claim survives in narrowed form. The representation
does encode label-relevant structure without ever observing a label, since
0.756 is well above chance on a strictly later period. But the projection does
not show distinct regions, only local concentration, and the in-distribution
figure overstates transfer by 0.18 ROC-AUC. Only the chronological value is
comparable with the rest of the study.

---

## E14 / E14b — External CoinJoin ground truth

**Question.** Every earlier experiment measured the screening heuristic against
a label produced by the same heuristic family. What does it achieve against
transactions confirmed as CoinJoin outputs from blockchain data?

**Rules.** Taken from Dumplings (github.com/nopara73/Dumplings), the reference
tool used in the CoinJoin measurement literature, not invented here.

* *Whirlpool*: native SegWit only; 5 to 10 inputs and outputs with equal
  counts; every output exactly equal; that value one of
  {0.001, 0.01, 0.05, 0.5} BTC; at least one input exactly pool-sized; every
  other input within 0.0011 BTC above the pool size.
* *Wasabi 2.x*: inputs exclusively P2WPKH or Taproot; at least 50 inputs; input
  and output values sorted descending; over 80 % of outputs drawn from the
  WabiSabi denomination set.

**Method.** The corpus records no per-output values, so nothing can be
confirmed locally. Candidates were selected by the necessary conditions the
corpus columns express, then every candidate was fetched from a public
explorer and tested against the full rule using real per-output values.
Confirmation comes from the blockchain, not from the corpus. All 6,209
transactions were verified: 5,608 fetched, 601 from cache, no failures.

**Results.**

| Group | n | Confirmed | Rate |
|---|---|---|---|
| Whirlpool-shaped | 4,137 | **3,839** | 92.8 % |
| Wasabi2-shaped | 1,522 | **652** | 42.8 % |
| `is_coinjoin_like`, random | 400 | 0 | 0.0 % |
| Label-negative, random | 150 | 0 | 0.0 % |

Confirmed Whirlpool transactions by pool: 1,753 at 0.001 BTC, 1,103 at 0.01,
780 at 0.05, 203 at 0.5. The ordering matches reported Whirlpool usage, where
the smallest pool is the busiest.

**The headline.** Stratified over the whole label-positive population, the
corpus label flags 110,352 transactions of which an estimated 4,491 are
confirmed CoinJoin outputs.

| Stratum | n | Confirmed rate |
|---|---|---|
| Whirlpool-shaped | 4,137 | 0.928 |
| Wasabi2-shaped | 1,522 | 0.428 |
| Remainder | 104,693 | 0.000 (95 % CI 0 to 0.0095) |

**Precision 4.07 %**, upper bound 4.97 %. Recall is near total, because every
confirmed transaction satisfies the label rule by construction: Whirlpool is
5-in/5-out and Wasabi2 has at least 50 of each, both of which clear the
threshold of four.

**Interpretation.** `is_coinjoin_like` is a permissive shape filter, not a
CoinJoin detector. It admits roughly twenty-four transactions for every real
CoinJoin it contains. That is a usable first-stage screen in a pipeline whose
second stage does the discriminating work, and it is not a basis for any
attribution. The figure is now measured against blockchain truth rather than
argued from the label's own definition.

**What this changes.** The study is no longer limited to characterisation. A
confirmed positive set of 4,491 transactions exists, together with 298
Whirlpool-shaped and 870 Wasabi2-shaped transactions that failed verification.
Those failures are the valuable negatives: transactions carrying CoinJoin
shape that are not CoinJoins, which is precisely what a forensic tool must
reject. E15 uses them.

**Fetching conduct.** A first pass used ten workers against one explorer, was
rate-limited with HTTP 429, and then made almost no progress while still
issuing requests. It was stopped. `research/src/explorer.py` replaced it:
requests spread across several explorers, a per-endpoint cooldown that rests
one returning 429 or 5xx while others continue, and a shared token bucket
holding the aggregate near 2.5 requests per second. The completed run recorded
27 throttle events, all absorbed without a single failed transaction.

---

## E15 — Detection against confirmed labels

**Question.** With 4,491 confirmed CoinJoin transactions and 1,168 shaped
transactions that failed verification, can the corpus features distinguish
them? This is the first detection question in the study whose labels do not
come from the heuristic being evaluated.

**Design.** Four regimes, because a single number would repeat the mistake the
study set out to document.

| Task | Classes | Features | Purpose |
|---|---|---|---|
| A | confirmed vs random corpus | all 26 | trivial; shape separates the sampling frame |
| B | confirmed vs look-alike, pooled | 23, shape withheld | contaminated by group membership |
| C | confirmed vs look-alike, within group | 23 | removes the group shortcut |
| C-strict | same | 13: fee, size, timing only | removes every arithmetic route to the label |

Task B pools Whirlpool-shaped candidates, 92.8 % positive, with Wasabi2-shaped
candidates, 42.8 % positive. Those groups differ by input count, which size,
virtual size and weight encode even when the count columns are withheld, so a
model can score well by recognising the group and predicting its base rate.
Task C runs inside each group, where that shortcut does not exist.

C-strict withholds every value and count column. Each offers a route back to
the per-output value that defines the label: `avg_output_value` *is* the common
output value of a confirmed Whirlpool transaction, and `total_output_value`
divided by `output_count` recovers it. What remains appears in no detection
rule.

**Results (test split, chronological, mean over 5 seeds).**

| Task | Model | F1 | Precision | Recall | PR-AUC | MCC |
|---|---|---|---|---|---|---|
| C, Whirlpool | HistGradientBoosting | 0.9973 | 0.9947 | 1.0000 | 1.0000 | 0.9726 |
| C, Whirlpool | RandomForest | 0.9773 | 0.9765 | 0.9781 | 0.9948 | 0.7722 |
| **C-strict, Whirlpool** | **HistGradientBoosting** | **0.9957** | 0.9915 | 1.0000 | 1.0000 | **0.9559** |
| C-strict, Whirlpool | RandomForest | 0.9800 | 0.9880 | 0.9721 | 0.9977 | 0.8136 |
| C-strict, Whirlpool | **RuleBaseline** | 0.9663 | 0.9349 | 1.0000 | 0.9349 | **0.5823** |
| C-strict, Wasabi2 | RandomForest | 0.8491 | 1.0000 | 0.7377 | 0.9214 | 0.8103 |
| C-strict, Wasabi2 | HistGradientBoosting | 0.8451 | 0.9890 | 0.7377 | 0.9623 | 0.8030 |

**The rule baseline matters.** A confirmed Whirlpool transaction has every
output equal to a pool denomination, so its mean output value sits exactly on
one, to within float32 noise: the maximum relative distance among confirmed
transactions is 4.75e-08. The rule "distance below 1e-7" is therefore the
strongest single condition the corpus columns express, and it is stable from
1e-7 through 1e-4. It reaches recall 1.000 but precision only 0.9349, because
roughly half the unconfirmed candidates also sit on a denomination and fail on
conditions the corpus cannot see, such as input values outside the pool
tolerance or a non-SegWit script.

That is exactly where the trained model earns its place. On MCC, the
appropriate metric at 92.8 % positives, it reaches 0.9559 against the rule's
0.5823. F1 hides the difference because the positive class dominates.

**Interpretation.** Detection of protocol CoinJoins from corpus features is
achievable and the result is externally grounded, which no earlier experiment
in this study could claim. Two qualifications belong with it. Achievability
reflects how rigidly these protocols constrain transaction structure: a
Whirlpool round is a near-identical template, and recognising a template is not
a demanding inference. And the finding does not extend to CoinJoins outside
the two protocols verified here, whose structures are unknown by construction.
The Wasabi2 task, where recall stalls at 0.7377 with precision at 1.000, is the
more representative picture of a harder population.

---

## E16 — Uncertainty on the detection result

**Why.** E15 reported a Matthews correlation of 0.9559 against the rule
baseline's 0.5823 with no interval attached. That is the omission this study
criticises elsewhere, and it matters more than usual here: the Whirlpool task
is 92.8 percent positive, so the chronological test split holds 1,035
transactions of which only **102 are negative**, and every discrimination
statistic rests on those.

**Method.** Percentile bootstrap over test transactions, 5,000 resamples, with
seed variance reported separately as in E10. A paired bootstrap compares model
against rule on the same resampled transactions, so the comparison is not
confounded by which transactions a resample happens to contain. Resamples in
which one class vanishes were counted rather than silently dropped; with 102
negatives that is a real possibility, and **none of the 5,000 draws was
degenerate**.

**Results (test split, strict regime: fee, size and timing only).**

| Detector | MCC | 95 % CI | CI width | F1 | 95 % CI |
|---|---|---|---|---|---|
| Rule baseline | 0.5823 | [0.4994, 0.6572] | 0.158 | 0.9663 | [0.9581, 0.9739] |
| **Hist. Grad. Boosting** | **0.9559** | **[0.9232, 0.9830]** | 0.060 | 0.9957 | [0.9925, 0.9984] |
| Random Forest | 0.8595 | [0.8020, 0.9094] | 0.107 | 0.9864 | [0.9809, 0.9914] |

Seed variance is negligible beside test variance: HistGradientBoosting is
deterministic under a fixed seed (sd 0.0000) and Random Forest varies by
sd 0.0129, against bootstrap interval widths of 0.06 and 0.11. The dominant
uncertainty is which transactions the test period contained, not which
initialisation the model drew, which is the opposite of the situation on
Elliptic in E10 and follows from the small negative class.

**Paired comparison against the rule, same resamples.**

| Model | Δ MCC | 95 % CI | p | Δ F1 | 95 % CI |
|---|---|---|---|---|---|
| Hist. Grad. Boosting | +0.3736 | [+0.2969, +0.4567] | < 0.0001 | +0.0294 | [+0.0220, +0.0374] |
| Random Forest | +0.2629 | [+0.1740, +0.3570] | < 0.0001 | +0.0187 | [+0.0108, +0.0272] |

**Interpretation.** The advantage over the rule is robust to test-set
resampling: the interval on the difference excludes zero by a wide margin and
its lower bound, +0.2969, still represents a large improvement in
discrimination. The F1 column shows again why the metric choice matters. The
same comparison in F1 terms is +0.0294, which reads as a rounding difference,
while in MCC terms it is +0.3736. At 92.8 percent positives, F1 is dominated
by the majority class and conceals the difference the study is reporting.

The interval should nevertheless be quoted with the result. A 95 percent
interval of [0.9232, 0.9830] is tight enough to support the claim and wide
enough that the point estimate alone would overstate the precision of the
measurement.

## E17 — Does the strict regime survive without the size family?

**Motivation.** Predictors that directly or
indirectly reproduce the verification criteria must be controlled, so that the
models can be shown to learn forensic characteristics rather than to reproduce
rule-based labels.

**Script.** `experiments/exp17_strict_regime_audit.py`
**Input.** `results/e14b_all_verified.csv` joined to the author corpus.
**Config.** E15's protocol exactly: chronological 60/15/25 split by timestamp,
scaler fitted on training rows, threshold selected on validation and frozen,
`build_model` copied verbatim from E15, 20 seeds.
**Output.** `results/e17_strict_regime_audit.csv`,
`results/e17_strict_regime_aggregate.csv`

The strict regime is decomposed into four feature regimes per candidate group.
`strict` is the E15 regime and is included for replication;
`size_only` keeps `size`, `vsize`, `weight`; `strict_no_size` withholds them;
`fee_timing` keeps fee and calendar fields alone.

**Replication.** `whirlpool_strict` under HistGradientBoosting returns
F1 0.9957, precision 0.9915, recall 1.0000, MCC 0.9559, identical to E15.
The decomposition therefore measures the reported result.

**Whirlpool group, MCC.**

| Regime | Features | Hist. Grad. Boosting | Random Forest | Logistic Regression |
|---|---|---|---|---|
| strict | 13 | 0.9559 | 0.8608 | 0.6532 |
| size_only | 3 | 0.9726 | 0.8312 | 0.8083 |
| strict_no_size | 10 | 0.2669 | 0.5291 | 0.2040 |
| fee_timing | 5 | 0.0378 | 0.0022 | 0.0514 |

**WabiSabi group, MCC.**

| Regime | Features | Hist. Grad. Boosting | Random Forest | Logistic Regression |
|---|---|---|---|---|
| strict | 13 | 0.8030 | 0.8071 | 0.9577 |
| size_only | 3 | 0.7524 | 0.7331 | 0.6057 |
| strict_no_size | 10 | 0.9348 | 0.9281 | 0.9638 |
| fee_timing | 5 | 0.5554 | 0.5202 | 0.2586 |

**Fingerprint probe.** Within a fixed input/output shape, virtual size is
near-deterministic for confirmed Whirlpool transactions and variable for
look-alikes at the same shape.

| Shape | Confirmed | Look-alikes | Confirmed vsize | Look-alike vsize | Look-alikes inside the confirmed 5 to 95 percent band |
|---|---|---|---|---|---|
| 5x5 | 2,435 | 137 | 505.2 +/- 0.4 | 520.2 +/- 23.6 | 1.5 % |
| 6x6 | 397 | 51 | 604.1 +/- 0.3 | 618.2 +/- 18.6 | 3.9 % |
| 7x7 | 254 | 37 | 703.0 +/- 0.4 | 744.8 +/- 92.2 | 0.0 % |
| 8x8 | 753 | 71 | 801.9 +/- 0.4 | 814.0 +/- 1.5 | 0.0 % |

Across 3,839 confirmed Whirlpool transactions virtual size takes 12 distinct
values; across 298 look-alikes it takes 56.

**Interpretation.** For Whirlpool the strict-regime result is carried entirely by
the size family. Three size columns alone exceed the full strict regime,
0.9726 against 0.9559, and withholding them reduces MCC to 0.2669. The
fingerprint probe explains why: Whirlpool constructs byte-identical
transactions by design, so virtual size is a twelve-entry lookup for pool
membership rather than a behavioural attribute. The argument
that what remains in the strict regime does not appear in any detection rule,
so that separation surviving there is not definitional, does not hold, because
E08b establishes that virtual size is an
affine function of the input and output counts and the Whirlpool rule requires
a fixed shape.

For WabiSabi the direction reverses. Withholding the size family improves
detection, from 0.8030 to 0.9348 under HistGradientBoosting and from 0.9577 to
0.9638 under Logistic Regression. WabiSabi admits variable denominations and
participant counts, so no size template exists, and the surviving signal comes
from address reuse, locktime, version, replace-by-fee signalling, OP_RETURN
presence and timing. This is the regime in which the models demonstrably learn more than the rule.

**Secondary finding.** With E15's hyperparameters copied verbatim, the Random
Forest rows still differ from the earlier E15 figures (WabiSabi strict 0.8461
here against 0.8491, Whirlpool strict 0.8608 against 0.8136). E20 traces the
difference to a split construction that depended on the interpreter hash seed.

## E18 — Does the frozen representation contribute structure, or capacity?

**Motivation.** The fused model has more parameters
than the arm it is compared against, and no control separates learned
structural information from added capacity or from the regularising effect of a
fixed extra input. This experiment adds a parameter-matched comparison and a
randomly initialised frozen representation.

**Script.** `experiments/exp18_representation_controls.py`
**Input.** Elliptic Data Set, 203,769 nodes, 165 base features.
**Config.** Inductive regime, E05's training protocol, early stopping on
validation PR-AUC, threshold selected on validation and frozen, 20 seeds.
`MATCHED_HEAD_DIM = 186` so that the widened head lands within 18 parameters
of the fused arm.
**Output.** `results/e18_representation_controls.csv`,
`..._aggregate.csv`, `..._tests.csv`, `..._summary.json`

| Arm | Trainable params | F1 | sd | MCC | PR-AUC | Paired difference vs fusion | p |
|---|---|---|---|---|---|---|---|
| fusion | 131,588 | 0.5282 | 0.0188 | 0.5361 | 0.5013 | - | - |
| fusion_random | 131,588 | 0.5232 | 0.0316 | 0.5299 | 0.4999 | -0.0050 | 0.51 |
| fusion_shuffled | 131,588 | 0.4626 | 0.0717 | 0.4563 | 0.4387 | -0.0656 | 5.6e-4 |
| fusion_noise | 131,588 | 0.4417 | 0.0440 | 0.4277 | 0.4204 | -0.0864 | 1.6e-8 |
| gat_zero_dgi | 123,396 | 0.4562 | 0.0586 | 0.4448 | 0.4454 | -0.0720 | 3.8e-5 |
| gat_matched | 131,570 | 0.4467 | 0.0655 | 0.4384 | 0.4275 | -0.0815 | 6.0e-5 |

**Interpretation.** Four of the five controls lose and one does not, which
decomposes the gain precisely.

The frozen branch is not added capacity: `gat_matched` carries 131,570
trainable parameters against the fused arm's 131,588 and still loses 0.0815 F1
at p = 6.0e-5. It is not a generic regularising input either, since a frozen
Gaussian matrix matched to the embedding's first two moments loses 0.0864. The
representation must also correspond to the node it is attached to, because
permuting its rows, which preserves the marginal distribution exactly, loses
0.0656. The three alternative explanations are therefore excluded.

The self-supervised objective, however, contributes nothing measurable. An
encoder that is randomly initialised and never trained performs identically,
0.5232 against 0.5282 with p = 0.51, and its MCC and PR-AUC fall inside the
same interval. An untrained two-layer graph convolution is still a random
projection of each node's own neighbourhood, so it supplies structure without
learning. The defensible claim is that a frozen structural view of the graph
improves a supervised attention model and does not need to be trained in order
to do so; the stronger claim that Deep Graph Infomax pre-training is the better
modelling strategy is not supported by this architecture.

## E19 — Rolling-origin evaluation and the drift remedy

**Motivation.** Two questions. The first is a strictly
prospective evaluation in which future graph nodes, edges and neighbourhood
statistics cannot influence earlier predictions, through incremental graph
construction. The second is whether threshold recalibration remedies the
collapse after time step 42, as the gentler fall in ROC-AUC than in F1
suggests it might.

**Script.** `experiments/exp19_rolling_origin.py`
**Config.** Origins 42 to 49. At each origin the graph is rebuilt from time
steps up to and including the origin, so no later node, edge, scaler statistic
or pre-training sample exists. The encoder is fitted on the subgraph up to
t-1, the classifier trains on labelled nodes up to t-2 and selects on t-1, and
step t is scored once. 5 seeds.
**Output.** `results/e19_rolling_origin.csv`, `..._per_step.csv`,
`..._overall.csv`, `..._summary.json`

**Step 42, the last pre-shutdown step.**

| Arm | F1 | MCC | ROC-AUC |
|---|---|---|---|
| frozen | 0.7825 | 0.7642 | 0.9451 |
| recalibrated | 0.7881 | 0.7695 | 0.9451 |
| retrained | 0.7921 | 0.7696 | 0.9568 |

**Steps 43 to 49, paired over 35 (seed, step) observations.**

| Arm | F1 | MCC |
|---|---|---|
| frozen | 0.0755 | 0.0772 |
| recalibrated | 0.0857 | 0.0618 |
| retrained | 0.1611 | 0.1493 |

| Comparison | d F1 | p | Wilcoxon p | d MCC | p | Wilcoxon p |
|---|---|---|---|---|---|---|
| recalibrated minus frozen | +0.0102 | 0.69 | 0.50 | -0.0154 | 0.46 | 0.76 |
| retrained minus frozen | +0.0856 | 0.032 | 0.025 | +0.0721 | 0.064 | 0.033 |
| retrained minus recalibrated | +0.0754 | 0.0056 | 0.0041 | +0.0874 | 0.021 | 0.038 |

**Frozen arm, per time step, with the labelled positive count.**

| Step | ROC-AUC | F1 | Illicit nodes | Labelled nodes |
|---|---|---|---|---|
| 42 | 0.9451 | 0.7825 | 239 | 2,154 |
| 43 | 0.8193 | 0.0000 | 24 | 1,370 |
| 44 | 0.5810 | 0.0497 | 24 | 1,591 |
| 45 | 0.8275 | 0.0000 | 5 | 1,221 |
| 46 | 0.9397 | 0.3310 | 2 | 712 |
| 47 | 0.7521 | 0.0000 | 22 | 846 |
| 48 | 0.8823 | 0.1356 | 36 | 471 |
| 49 | 0.5036 | 0.0120 | 56 | 476 |

**Interpretation, prospectivity.** Strict prospectivity costs nothing. At step 42 the
incrementally constructed arm matches the main protocol, 0.7921 against
0.7825, and across the post-shutdown steps it is better rather than worse.
There is therefore no evidence that the reported figures were inflated by
lookahead through graph construction. This is the expected outcome, because the
Elliptic graph contains no cross-timestep edges and standardisation already
used training rows only, but it is now demonstrated rather than assumed.

**Interpretation, recalibration.** The candidate remedy does not work.
Reselecting the threshold on the most recent labelled step leaves F1 unchanged
within noise, +0.0102 at p = 0.69, and moves MCC in the wrong direction,
-0.0154 at p = 0.46. It buys recall at the cost of precision, 0.167 to 0.361
overall, with no net gain in either balanced metric. Periodic retraining does
help, +0.0856 F1 at p = 0.032, and beats recalibration more cleanly than it
beats the frozen baseline. The operational recommendation is therefore a
retraining schedule, not rethresholding.

The inference behind that candidate is also invalid. ROC-AUC does not
fall as sharply as F1, but a high ROC-AUC does not imply that a threshold
exists which recovers usable precision: step 45 returns ROC-AUC 0.8275 with F1
exactly zero under every arm, and step 46 returns 0.9397. ROC-AUC is nearly
insensitive to the number of positives and F1 is not.

**Power limitation.** The post-shutdown window
contains 169 labelled illicit nodes across seven time steps, between 2 and 56
per step. Step 46's ROC-AUC of 0.9397 rests on two positives. Neither F1 nor
MCC can be estimated with useful precision on steps of that size, so the
comparison above establishes a direction rather than an effect size, and the
retraining advantage should be quoted with that caveat. A further caveat
applies to its attribution: the retrained arm trains on labelled nodes up to
t-2 and so also has more recent data than the frozen arm, which trains up to
step 34, so the gain is attributable to training-data recency and cannot be
separated from prospectivity in this design.

## E20 — Why E15's Random Forest rows could not be reproduced

**Motivation.** Found while preparing E17. E16 and E17 agree with each other to
four decimal places and both disagree with E15 on every Random Forest row,
while matching it exactly on HistGradientBoosting, LogisticRegression and the
rule baseline. The earlier reported figures match none of the three.

**Script.** `experiments/exp20_table12_determinism.py`
**Output.** `results/e20_hashseed_probe.json`, `results/e20_table12.csv`,
`results/e20_table12_aggregate.csv`, `results/e20_regimes.csv`,
`results/e20_regimes_aggregate.csv`, `results/e20_vsize_fingerprint.csv`,
`results/e20_vsize_fingerprint.json`

**Cause.** E15 collects group membership into Python `set` objects and builds
its frame with `feats.loc[list(ids_pos)]`. Iteration order over a set of
strings depends on the interpreter hash seed, which is randomised per process,
so the row order preceding the chronological sort differs between runs. The
sort on `timestamp` uses the pandas default, which is not stable, and 791 of
the 4,137 Whirlpool candidates share a timestamp with at least one other
candidate. Rows tied on the sort key therefore fall on different sides of the
60/15/25 boundaries from one run to the next. Deterministic learners absorb
this, which is why only the Random Forest rows disagreed.

**Probe, E15's own construction under five hash seeds.**

| PYTHONHASHSEED | Strict RF MCC | Strict RF F1 |
|---|---|---|
| 0 | 0.8629 | 0.9868 |
| 1 | 0.8607 | 0.9864 |
| 2 | 0.8704 | 0.9876 |
| 3 | 0.8583 | 0.9860 |
| 4 | 0.8701 | 0.9875 |

Five seeds, five distinct results, spanning 0.0121 of MCC. The test split size
and class balance are stable at 933 positives in 1,035, so the variation is in
which transactions land in which split, not in how many. The earlier
reported 0.8136 falls outside this span and comes from an earlier run again.

**Fix.** Identifiers are taken in sorted order and the chronological sort is
stable (`kind="mergesort"`), so the split is a function of the data alone.
Everything else is E15's protocol unchanged.

| Group and regime | Model | F1 | Precision | Recall | MCC |
|---|---|---|---|---|---|
| Whirlpool, all features | Hist. Grad. Boosting | 0.9973 | 0.9947 | 1.0000 | 0.9726 |
| | Random Forest | 0.9770 | 0.9773 | 0.9768 | 0.7687 |
| | Logistic Regression | 0.9627 | 0.9434 | 0.9829 | 0.5530 |
| Whirlpool, strict | Hist. Grad. Boosting | 0.9957 | 0.9915 | 1.0000 | 0.9559 |
| | Random Forest | 0.9873 | 0.9840 | 0.9906 | 0.8685 |
| | Logistic Regression | 0.9706 | 0.9497 | 0.9925 | 0.6532 |
| | Rule baseline | 0.9663 | 0.9349 | 1.0000 | 0.5823 |
| WabiSabi, all features | Hist. Grad. Boosting | 0.8098 | 1.0000 | 0.6803 | 0.7690 |
| | Random Forest | 0.8425 | 1.0000 | 0.7279 | 0.8032 |
| | Logistic Regression | 0.9878 | 0.9837 | 0.9918 | 0.9820 |
| WabiSabi, strict | Hist. Grad. Boosting | 0.8451 | 0.9890 | 0.7377 | 0.8030 |
| | Random Forest | 0.8480 | 1.0000 | 0.7361 | 0.8091 |
| | Logistic Regression | 0.9712 | 0.9752 | 0.9672 | 0.9577 |

Every HistGradientBoosting, LogisticRegression and rule-baseline figure
reproduces the earlier figures exactly, which confirms the defect was confined to
the one learner sensitive to split membership and leaves the headline 0.9559
untouched. All three learners are now reported for every group, including the WabiSabi
all-features block.

**Regime decomposition under the deterministic construction**, repeating E17.
MCC, mean over five seeds.

| Group | Regime | Features | HGB | RF | LogReg |
|---|---|---|---|---|---|
| Whirlpool | strict | 13 | 0.9559 | 0.8685 | 0.6532 |
| Whirlpool | size_only | 3 | 0.9726 | 0.8306 | 0.8083 |
| Whirlpool | strict_no_size | 10 | 0.2669 | 0.5454 | 0.2040 |
| Whirlpool | fee_timing | 5 | 0.0378 | 0.0065 | 0.0514 |
| WabiSabi | strict | 13 | 0.8030 | 0.8091 | 0.9577 |
| WabiSabi | size_only | 3 | 0.7524 | 0.7350 | 0.6057 |
| WabiSabi | strict_no_size | 10 | 0.9348 | 0.9322 | 0.9638 |
| WabiSabi | fee_timing | 5 | 0.5554 | 0.5202 | 0.2586 |

E17's conclusions are unchanged in every respect.

**Virtual-size fingerprint**, now committed to a script rather than computed
ad hoc. Confirmed Whirlpool rounds take 12 distinct virtual sizes across 3,839
transactions; 298 look-alikes take 56. Mean input count is 5.82 for confirmed
rounds against 6.17 for look-alikes, so the signal is the serialisation
template and not the count.

| Shape | Confirmed | Look-alikes | Confirmed vsize | cv | Look-alike vsize | Inside band |
|---|---|---|---|---|---|---|
| 5x5 | 2,435 | 137 | 505.2 +/- 0.4 | 0.0008 | 520.2 +/- 23.6 | 1.5 % |
| 6x6 | 397 | 51 | 604.1 +/- 0.3 | 0.0005 | 618.2 +/- 18.6 | 3.9 % |
| 7x7 | 254 | 37 | 703.0 +/- 0.4 | 0.0006 | 744.8 +/- 92.2 | 0.0 % |
| 8x8 | 753 | 71 | 801.9 +/- 0.4 | 0.0005 | 814.0 +/- 1.5 | 0.0 % |

**Interpretation.** This is the same class of defect the article documents
elsewhere, found in the article's own code: a protocol choice that makes a
reported figure depend on something other than the data. It is disclosed in
the paper rather than corrected silently, and the diagnostic generalises:
any evaluation that derives a split from a sort on a column with ties should
fix the pre-sort order and use a stable sort.

---

## E21 — Bootstrap on the deterministic split, and what carries the WabiSabi result

**Commit** `7c62ae9`

**Bootstrap.** E16 used a split that was not deterministic, so its Random
Forest figure (0.8595) disagreed with E20 (0.8685). E21 repeats E16's bootstrap
on E20's split. E21 replaces E16 as the source of the bootstrap table.

| Detector | MCC | 95 % CI | Difference from rule | 95 % CI |
|---|---|---|---|---|
| Rule baseline | 0.5823 | [0.5004, 0.6573] | reference | n/a |
| HGB | 0.9559 | [0.9232, 0.9831] | +0.3736 | [+0.2959, +0.4567] |
| Random Forest | 0.8685 | [0.8136, 0.9162] | +0.2886 | [+0.2041, +0.3787] |

MCC and its interval are means over five seeds; the paired difference is for
seed 42.

**Version ablation, WabiSabi.** MCC, mean over five seeds.

| Regime | HGB | RF | LogReg |
|---|---|---|---|
| Strict, size withheld | 0.9348 | 0.9322 | 0.9638 |
| Size and version withheld | 0.6317 | 0.5783 | 0.4299 |
| Version only | 0.8449 | 0.8449 | 0.8449 |

Transaction version is 1 in 651 of 652 confirmed rounds and in 102 of 870
look-alikes. `address_reuse` and `has_op_return` are constant in this group.
E17's statement that WabiSabi detection is not template recognition is
therefore withdrawn: most of the result is a serialisation fingerprint.

**How it was run.** On the 5,659 candidates, with features rebuilt from the
deposited explorer responses rather than read from the full corpus. The rebuilt
features reproduce E20's published per-seed results exactly for the Whirlpool
strict regime (HGB and Random Forest, all five seeds). A run on the full corpus
is still to be recorded.
