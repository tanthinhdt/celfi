# CelFi architecture

## Main architecture

The main model uses **AAC20 + CKSAAP + CTDC + QSO** with the
`post_cnn3_film` topology, frozen ESM-C 300M residue states and two FiLM layers.
Both inputs derive from the same canonical 20-letter residue sequence. The
topology runs with the auxiliary encoder disabled.

```mermaid
flowchart TD
    seq["Canonical peptide sequence (L residues)"]
    seq --> esmc["Frozen ESM-C 300M<br/>Last-layer residue states (L × 960)"]
    seq --> features["AAC20 · CKSAAP · CTDC · QSO<br/>1,707 descriptor values"]
    esmc --> residue["Project to width 128, add encoder identity,<br/>and layer-normalize"]
    features --> descriptor["Impute, standardize, and tokenize<br/>32 descriptor tokens × 128 channels"]

    residue --> film1["Descriptor-to-residue FiLM<br/>Same channel scales and shifts at each residue"]
    descriptor -. mean of 32 tokens .-> film1
    film1 -->|Add residue modality embedding| joint["Joint input<br/>Learned CLS + residue tokens + descriptor tokens"]
    descriptor -->|Normalize and add descriptor modality embedding| joint
    joint --> transformer["Joint Transformer<br/>2 layers, 4 heads, residue padding masked"]

    transformer -->|Updated CLS| global["Global state g (128)"]
    transformer -->|Contextual residue states| cnn["Masked depthwise CNN<br/>Kernel width 3, channels 128 → 32 → 128"]
    cnn --> pool["Masked mean across residues<br/>Local vector z (128)"]
    pool --> film2["Global-to-local FiLM<br/>Scales and shifts the pooled local vector"]
    global -. conditioning input .-> film2
    film2 --> project["Bias-free projection W"]
    project --> merge["Add global and modulated local vectors"]
    global --> merge
    merge --> classifier["Classifier (128 → 64 → 1) and sigmoid"]
    classifier --> score["CPP score"]

    classDef film fill:#e5efff,stroke:#315eaa,color:#14284d,stroke-width:2px;
    class film1,film2 film;
```

Dashed arrows carry the conditioning inputs. Each FiLM block uses its own
128→32→256 GELU MLP to produce a scale adjustment and a shift for each of the
128 channels. The descriptor-to-residue block broadcasts these coefficients over
residues. The global-to-local block applies them once after pooling.

### Descriptor stream

| Block | Raw coordinates | `block32_v1` slots (zero-based) | Definition |
| --- | ---: | --- | --- |
| AAC20 | 20 | 0–19 | Fractions of the 20 canonical residues |
| CKSAAP | 1,600 | 26 | Ordered residue-pair frequencies at gaps 0–3 |
| CTDC | 39 | 29 | Fractions for three residue groups across each of 13 physicochemical properties |
| QSO | 48 | 23 | Quasi-sequence-order descriptors using Schneider–Wrede and Grantham distances, lags 1–4, and weight 0.1 |

The four blocks contribute **1,707 active raw coordinates**. Fit descriptor
scaling on the fitting partition and use the existing `block32_v1` adapter
to produce 32 tokens. AAC20 contributes one scalar per slot. Each of CKSAAP,
CTDC and QSO uses its registered block projection and slot. Other slots retain
their token identities with descriptor values and missingness masked. See the
[feature definitions](../celfi/features.py), [block schema](../celfi/schema.py)
and the token adapter `Block32FusionModel.descriptor_tokens` in
[model.py](../celfi/model.py).

### Residue stream and classification

1. Project the last-layer residue states from frozen
   `EvolutionaryScale/esmc-300m-2024-12` to width 128. Mean-pool all 32 descriptor
   tokens and transform the mean with a 128→32→256 GELU MLP. Its scales and
   shifts modulate the normalized residue states before the residue modality
   vector is added.
2. Pass CLS, the modulated residue tokens and descriptor tokens through the
   two-layer joint Transformer, masking residue padding.
3. Take the contextual residue outputs through the masked width-3 depthwise CNN
   with a 32-channel bottleneck and apply masked mean pooling. A second
   128→32→256 GELU MLP takes joint CLS and scales and shifts the pooled local
   vector. Both FiLM MLPs initialize to identity modulation.
4. Apply a bias-free projection to the modulated local vector, add it to joint
   CLS and use the 128→64→1 classifier with a sigmoid CPP score.

See the [frozen configuration](../celfi/config.py) and the
`PostJointLocalModel` / `CelFiModel` classes in [model.py](../celfi/model.py).

### Evidence and status

The four-block model was fitted on all 1,607 CPP1708 development records. The
seed-11 fit and four robustness fits were evaluated on the published test set,
which earlier studies in the parent research workspace had already scored, so
that evaluation is a repeated, exploratory test use rather than a single-use
held-out estimate. The report compares both frozen test targets against prior
in-house models, published-architecture refits and descriptor floors. See the
[test report](../results/cpp1708/test_report/REPORT.md) and
[PROVENANCE.md](../PROVENANCE.md).

Interpretation studies (descriptor attribution and residue substitution
scanning) and the ablations that motivated this topology live in the parent
research workspace and are outside this release.
