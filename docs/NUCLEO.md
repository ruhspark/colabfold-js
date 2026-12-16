# Nucleo (`nucleo1` — `nucleo_post_casp` v1.0.3)

Core browser port of **Nucleo** (`nucleo_post_casp`, `RNA-Structure-AI-HHMI/nucleo` v1.0.3, Apache 2.0): Protenix v1.0.0 backbone (`c_s=384, c_z=128, c_m=64`, 48 pairformer blocks, 4 MSA blocks, 24 diffusion transformer blocks) fine-tuned for RNA and nucleic-acid 3D structure prediction.

## Attribution & License

Nucleo is licensed under the Apache License 2.0:
- Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute.
- Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
- Protenix backbone: Copyright 2024 ByteDance and/or its affiliates.

## Scope & Conditioning Conventions

Supports single-sequence and `.a3m` MSA folding plus **Nucleo conditioning** (`ContactMapModule` + `RnaTemplateEmbedder`) across CPU, WebGPU, and WebGL2:
- **Checkpoint requirement:** Targets `nucleo_post_casp` (`model.template_embedder.empty_returns_zero=True`), where empty templates are an exact no-op. `tools/convert_nucleo_blob.py` loads with `weights_only=True` (fail-closed unless `--unsafe-load` is explicitly passed), refuses CASP fleet checkpoints (`empty_returns_zero=False`, which double `z += z` on empty templates), and fails closed if `nucleo_config` is absent unless `--assume-empty-returns-zero` is passed explicitly.
- **Operating point:** Upstream defaults `N_cycle = 10` (`defaultRecycles: 9`, ten trunk passes) and `N_step = 200` (`defaultSteps: 200`), overridable by callers.
- **Dialect (`NUCLEO1`):** Inherits `PROTENIX2` with `pairInitFromSingle: true`, `recycleMcDropout: null`, `entityKey: "chain"` (distinct entities per identical polymer chain; ligands remain grouped), `familyMsa: "nucleo"`, `constraintFamily: "nucleo"`, `nucleicUnknownRepC1: true`, `rnaPtm: true`, `rnaTemplateEmbedder: true`, and `contactMapModule: true`. Backward-compatible with older core-only `nucleo1` bundles when unconditioned; refuses user templates or secondary-structure/contact constraints loudly if a bundle lacks those tensors.
- **`ContactMapModule` (Supplementary Algorithm 4):** Runs after `MSAModule` and before the 48-block `PairformerStack` (`z += dz; s += ds`), skipped as an exact no-op when no contacts are supplied. Supports dot-bracket secondary structure (`(...)`, pseudoknot `[...]`, `{...}`, `<...>`, `Aa`/`Bb`, unpaired `.-,_`, unambiguous multi-chain `:`/`&` separators, chain maps) and explicit signed contacts (`weight > 0` in contact, `< 0` far apart, `0` known in-between) via `options.secondaryStructure` / `options.constraints` (`shared/af3/featurise/constraints.js`).
- **`RnaTemplateEmbedder` (Supplementary Algorithm 3):** Runs before `MSAModule` (`z += z_tpl`), exact no-op when no template slots are supplied (`empty_returns_zero=True`). Featurizes PDB/mmCIF RNA `C1'`/`C1*` coordinates (full, partial/masked via `ranges`/`residueMap`, and multi-slot averaging up to `MAX_RNA_TEMPLATE_SLOTS = 4`) with Nucleo's strict open-interval 39-bin distogram (`3.25..52.0 Å`, step `1.25 Å`) + raw distance (`shared/af3/featurise/rna-template.js`).
- **`ptm_rna`:** US-align RNA $d_0$ (`tmScoreRnaD0`) computed over RNA tokens across CPU, WebGPU (within the 8-storage-binding floor via a single RNA-length-independent `pairHeads` shader reading scalar $d_0^2$ appended past `chain_info`), and WebGL2. Emitted as `ptm_rna` in confidence JSON only when `dialect.rnaPtm` is true and RNA tokens are present.
- **Usage:**
  ```js
  // Dot-bracket secondary structure (incl. pseudoknots) + explicit contacts
  const { batch } = af3BatchFromA3m("GGCCGAAGCGCACGGCCAAUAAGCGCAA", null, {
    ...featuriserDialect(NUCLEO1),
    chainKinds: ["rna"],
    secondaryStructure: "(((((..[[[[.))))).....]]]]..",
    constraints: [{ kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 0, residue: 28 }, weight: -1.0 }],
  });
  // RNA C1' 3D template from PDB or mmCIF (full or partial via ranges)
  const slot = rnaTemplateSlotFromStructure(pdbOrCifText, batch, { chain: "A", ranges: [[1, 16]] });
  const result = await foldBatch(device, batch, weights, { recycles: 9, steps: 200, templateSlots: [slot] });
  ```
- **Deferred (auxiliary only):** `ChemicalMappingHead` (does not affect 3D coordinates or confidence) and unused `atom_template_*` projections.

## Conversion & 100% Tensor Accounting

`tools/convert_nucleo_blob.py` enforces strict 100% accounting of every tensor in `nucleo_post_casp.pt` (raising `ValueError` on any unmapped or unexpected key):

| Category | Tensors | Params | Notes |
|---|---:|---:|---|
| Mapped to AF3-lineage Haiku records | 4,446 | 386.924 M | Core (`4,083`) + `ContactMapModule` (`242`) + `RnaTemplateEmbedder` (`121`) → 484 Haiku records (386.993 M incl. block-3 MSA zero-pad & `_1` aliases) |
| Skipped: `ChemicalMappingHead` | 248 | 12.640 M | Auxiliary 1D/2D reactivity head (does not affect 3D coordinates or confidence) |
| Skipped: `template_embedder.linear_no_bias_{1D,2D}*` | 5 | 0.035 M | Optional 1D/2D chemical mapping profile projections (deferred with `ChemicalMappingHead`) |
| Skipped: `template_embedder.input_s_ln.{weight,bias}` | 2 | 0.001 M | Dead-end `s` LayerNorm (untrained identity; `PairformerBlock` has no `s→z` path and `RnaTemplateEmbedder.forward` discards `s`) |
| Skipped: `template_embedder.linear_no_bias_contact*` | 2 | 0.0003 M | Disabled by `nucleo.py` (`enable_contact=False`) whenever `contact_map_module` is enabled |
| Skipped: `input_embedder.atom_template_*` | 4 | 0.067 M | Inert without atom templates |
| Skipped: `diffusion_module...atom_template_*` | 3 | 0.0004 M | Inert without atom templates (`transformer.py:670-676`) |
| Skipped: `confidence_head.{lower,upper}_bins` | 2 | 0.0001 M | Constant distogram edges verified against `[3.25..50.75]` step `1.25` |
| **Unaccounted** | **0** | **0** | **Strict assertion in `convert_nucleo_blob.py` & `test/convert_nucleo_blob_test.py`** |
| **Total checkpoint** | **4,712** | **399.667 M** | |

**Quantised bundle (`model-nucleo1-cond-int5`, `int5-g32` asymmetric):** **278.0 MiB** (`+13.6 MiB` over core-only `model-nucleo1-int5`; 5.31× compression from 1476.3 MiB float32), **16 shards**, max shard **40.5 MiB** (`293` int5-g32 tensors + `191` float32 norms/biases/Fourier/tiny conditioning input projections = 1.5 MiB).

## Parity & 10-Recycle Verification (Spark GB10)

Measured against real PyTorch FP32 (`nucleo_post_casp.pt`, `torch.float32`, TF32 disabled, `triangle_*="torch"`) on four targets:
- `rna_hairpin_32`: 32-nt canonical hairpin (`14` WC stem pairs + `GAAA` tetraloop, single-seq)
- `rna_msa_32`: same 32-nt RNA + 8-seq `.a3m` RNA MSA with deletions (`applyNucleoMsa` RNA path)
- `rna_homodimer_mg`: 2× 14-nt identical RNA chains + 2 `MG` ions (`entityKey: "chain"` + grouped ligands)
- `rna_protein_complex`: 20-aa protein + protein `.a3m` MSA + 16-nt RNA (`ptm` vs `ptm_rna` vs `iptm`)

### 1-Recycle Deterministic Seams vs PyTorch FP32

| Target | Arm | `s_inputs` | `s_trunk` | `z_trunk` | `dgram` | 1-step `x_denoised` | `plddt` | `pae` | `|Δptm_rna|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rna_hairpin_32` | JS CPU (`f32`) | `7.66e-8` | `1.75e-7` | `4.92e-7` | `5.85e-7` | — | — | — | `3.32e-8` |
| `rna_hairpin_32` | WebGPU (`f32`) | `7.40e-8` | `5.40e-7` | `7.94e-7` | `1.10e-6` | `1.04e-5` (0.0003 Å) | `1.22e-7` | `8.33e-7` | `3.91e-8` |
| `rna_hairpin_32` | WebGPU (`f16`) | `7.40e-8` | `1.23e-4` | `8.59e-4` | `9.00e-4` | `3.45e-3` (0.068 Å) | `1.22e-7` | `8.33e-7` | `3.91e-8` |
| `rna_hairpin_32` | WebGPU (`int5-g32`) | `2.01e-2` | `3.61e-2` | `4.45e-2` | `7.17e-2` | `3.34e-1` | `4.83e-4` | `1.92e-2` | `6.80e-3` |
| `rna_msa_32` | WebGPU (`f32`) | `7.63e-8` | `5.26e-7` | `7.84e-7` | `1.15e-6` | `3.59e-6` (0.0001 Å) | `1.26e-7` | `5.04e-7` | `6.15e-8` |
| `rna_homodimer_mg` | WebGPU (`f32`) | `8.04e-8` | `5.57e-7` | `8.83e-7` | `1.83e-6` | `2.16e-6` (0.0001 Å) | `2.05e-7` | `3.81e-7` | `5.32e-9` |
| `rna_protein_complex` | WebGPU (`f32`) | `6.32e-8` | `4.48e-7` | `7.47e-7` | `1.66e-6` | `4.28e-6` (0.0001 Å) | `2.34e-7` | `2.94e-7` | `3.82e-8` |

WebGPU single-variant `pairHeads` (`hasRnaTm`, scalar $d_0^2$ appended past `chain_info`) differential vs JS CPU `tmTermsFromLogits`: `tmRna` relRMS `4.48e-7`–`4.93e-7`, `|Δptm_rna|` `3.23e-8`–`1.13e-7` vs CPU (`5.03e-8`–`8.01e-8` vs PyTorch FP32) on `rna_hairpin_32` and `rna_protein_complex`, with zero pipeline recompilation across distinct RNA lengths.

### Full 10-Recycle (`N_cycle=10`, `N_step=200`) Folds on Spark GB10

| Target | Arm | Trunk-10 `z` relRMS | C1' RMSD | C1' lDDT | WC pairs | `ptm_rna` (PyTorch) | `O3'–P` (Å) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rna_hairpin_32` | PyTorch FP32 | — | — | — | 14/14 | 0.5870 | 1.587 | 4.43 |
| `rna_hairpin_32` | WebGPU `f32` | `7.78e-7` | 3.73 Å* | 0.9444 | 14/14 | 0.5731 (`-0.0139`) | 1.614 | 4.45 |
| `rna_hairpin_32` | WebGPU `f16` | `8.06e-4` | 3.73 Å* | 0.9444 | 14/14 | 0.5731 (`-0.0139`) | 1.615 | 4.36 |
| `rna_hairpin_32` | WebGPU `int5-g32` | `4.18e-2` | 3.77 Å* | 0.9259 | 14/14 | 0.5795 (`-0.0075`) | 1.526 | 3.79 |
| `rna_hairpin_32` | Stock Chrome `int5` | `4.18e-2` | 3.76 Å* | 0.9259 | 14/14 | 0.5795 (`-0.0075`) | 1.526 | 4.08 |
| `rna_msa_32` | WebGPU `int5-g32` | `5.21e-2` | 3.84 Å* | 0.8169 | 14/14 | 0.5784 (`+0.0086`) | 1.527 | 2.55 |
| `rna_homodimer_mg` | WebGPU `f32` | `7.79e-7` | 0.577 Å | 1.0000 | — | 0.6569 (`-0.0043`) | 1.618 | 4.30 |
| `rna_homodimer_mg` | WebGPU `int5-g32` | `4.53e-2` | 0.598 Å | 0.9962 | — | 0.6540 (`-0.0072`) | 1.533 | 3.65 |
| `rna_protein_complex` | WebGPU `f32` | `2.14e-2`† | 0.647 Å | 0.9375 | — | 0.5035 (`+0.0094`) | 1.596 | 4.62 |
| `rna_protein_complex` | WebGPU `int5-g32` | `5.19e-2` | 0.542 Å | 0.9706 | — | 0.5105 (`+0.0164`) | 1.495 | 3.80 |

\* On `rna_hairpin_32`, 10-recycle `z_trunk` is exact to `7.78e-7` (`f32`) and all 14/14 WC base pairs form (`C1' lDDT = 0.9444`); the 3.7 Å global RMSD is inferred to reflect helix-bend diffusion sampler variance across independent PRNG streams (PyTorch CUDA RNG vs JS `normalFrom(1)`), not trunk drift.
† For `N_msa > 1`, `msaNativeSample` draws a random MSA subset count per recycle (`Uniform[1, N_msa]`) with independent PRNGs; matching all rows gives `z_trunk = 7.47e-7`.

WebGL2 (`--no-webgpu`, `model-nucleo1-int5`, 1 recycle / 20 steps) verified clean on `rna_hairpin_32` (`ptm=0.7329, ptm_rna=0.6077, rigid=1.0056, O3'-P=1.511 Å, 12.0s`) and `rna_protein_complex` (`ptm=0.4695, ptm_rna=0.4572, rigid=1.0047, O3'-P=1.491 Å, 10.9s`).

### Conditioning Parity vs Real PyTorch FP32 (`ContactMapModule` & `RnaTemplateEmbedder`, Spark GB10)

1-recycle seam relRMS vs strict FP32 `nucleo_post_casp.pt` across six cases: `ss_hairpin_32` (dot-bracket SS), `ss_pseudoknot_28` (H-type pseudoknot + negative `-1.0` & zero `0.0` contacts), `tpl_full_32` (32-nt PDB `C1'` template), `tpl_partial_multi_32` (2-slot partial/masked `1..16` & `17..32`), `combined_ss_tpl_32` (SS + signed contacts + `C1'` template), and `uncond_hairpin_32` (exact no-op invariance):

| Case | Arm | `z_after_tpl` | `z_after_cm` | `s_after_cm` | `s_trunk` | `z_trunk` | `dgram` | `plddt` | `|Δptm_rna|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ss_hairpin_32` | JS CPU (`f32`) | `9.15e-8` | `1.30e-7` | `1.10e-7` | `1.81e-7` | `4.82e-7` | `5.84e-7` | `6.13e-7` | `3.02e-9` |
| `ss_hairpin_32` | WebGPU (`f32`) | `1.97e-7` | `2.18e-7` | `4.08e-7` | `4.13e-7` | `7.77e-7` | `1.13e-6` | `1.06e-6` | `8.15e-8` |
| `ss_hairpin_32` | WebGPU (`f16`) | `1.97e-7` | `1.31e-4` | `1.54e-5` | `1.23e-4` | `8.51e-4` | `9.32e-4` | `4.12e-4` | `6.40e-5` |
| `ss_hairpin_32` | WebGL2 (`f32`) | `1.30e-4` | `8.17e-5` | `2.20e-4` | — | `2.39e-4` | — | `3.48e-4` | `1.00e-4` |
| `ss_pseudoknot_28` | JS CPU (`f32`) | `8.79e-8` | `1.31e-7` | `1.08e-7` | `1.45e-7` | `4.63e-7` | `9.04e-7` | `3.34e-7` | `6.47e-8` |
| `ss_pseudoknot_28` | WebGPU (`f32`) | `1.98e-7` | `2.20e-7` | `4.03e-7` | `4.65e-7` | `7.86e-7` | `1.80e-6` | `7.52e-7` | `4.64e-8` |
| `ss_pseudoknot_28` | WebGL2 (`f32`) | `1.36e-4` | `8.25e-5` | `2.23e-4` | — | `2.38e-4` | — | `3.56e-4` | `8.52e-5` |
| `tpl_full_32` | JS CPU (`f32`) | `6.65e-6`‡ | — | — | `2.17e-7` | `8.54e-6` | `5.07e-6` | `2.71e-6` | `8.73e-7` |
| `tpl_full_32` | WebGPU (`f32`) | `6.65e-6`‡ | `8.57e-6` | `4.07e-7` | `4.96e-7` | `8.55e-6` | `5.26e-6` | `3.39e-6` | `9.56e-7` |
| `tpl_full_32` | WebGL2 (`f32`) | `1.24e-4` | `1.11e-4` | `2.18e-4` | — | `2.18e-4` | — | `3.37e-4` | `9.46e-5` |
| `tpl_partial_multi_32` | WebGPU (`f32`) | `4.09e-6`‡ | `3.80e-6` | `4.07e-7` | `4.95e-7` | `2.53e-6` | `1.68e-6` | `6.52e-7` | `1.27e-7` |
| `combined_ss_tpl_32` | JS CPU (`f32`) | `6.65e-6`‡ | `8.23e-6` | `1.12e-7` | `2.14e-7` | `8.75e-6` | `4.94e-6` | `3.99e-6` | `8.64e-7` |
| `combined_ss_tpl_32` | WebGPU (`f32`) | `6.65e-6`‡ | `8.24e-6` | `4.08e-7` | `3.77e-7` | `8.78e-6` | `4.99e-6` | `5.21e-6` | `9.77e-7` |
| `combined_ss_tpl_32` | WebGL2 (`f32`) | `1.24e-4` | `1.11e-4` | `2.20e-4` | — | `2.21e-4` | — | `4.59e-4` | `9.42e-5` |
| `uncond_hairpin_32` | WebGPU (`f32`) | `1.98e-7` | `2.16e-7` | `4.07e-7` | `5.29e-7` | `7.80e-7` | `1.09e-6` | `7.37e-7` | `9.24e-8` |

‡ PyTorch CUDA `torch.cdist` defaults to GEMM expansion (`sqrt(||x||² + ||y||² - 2x·y)`), yielding `0.0078125 Å` cancellation on the `i == j` diagonal vs exact `0.0 Å` Euclidean in JS CPU/WebGPU and CPU PyTorch (`0/1024` distogram bin mismatches).

**10-Recycle INT5-g32 Conditioning Folds (Spark GB10):**
- **Pseudoknot (`ss_pseudoknot_28`):** `5/5` Stem-1 + `4/4` pseudoknot Stem-2 pairs formed (`ptm_rna = 0.5654`, `pLDDT = 96.71`, `3.94s`).
- **Bistable 29-nt RNA switch:** Mutually exclusive State A vs State B dot-bracket conditioning drives a `19.68 Å` C1' structural switch (`cond-A` forms `3/7` Stem-A vs `cond-B` `0/7` Stem-A, `7/7` Stem-B).
- **RNA `C1'` template guidance:** On a 32-nt non-hairpin RNA (`GCGAAACGCAAUGCUUAGCGAAACGCAAUGCU`), supplying the 32-nt hairpin `C1'` template pulls C1' RMSD from `12.662 Å` (unconditioned, `ptm_rna = 0.3928`) down to `4.073 Å` (`ptm_rna = 0.4480`); on `tpl_full_32`, `ptm_rna` rises from `0.5795` → `0.6759` (`pLDDT = 98.25`, `14/14` WC pairs, `3.56s`).
