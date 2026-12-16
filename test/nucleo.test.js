/**
 * Nucleo (`nucleo1`, `nucleo_post_casp` v1.0.3, Apache 2.0) unit tests:
 * dialect flags, entity splitting (`entityKey: "chain"`), unknown nucleotide C1' rep atom,
 * dialect-scoped RNA & protein MSA merging, US-align RNA d0 & `ptm_rna`, template-free
 * loader cross-checks, and refusal on user-supplied templates.
 *
 * Runs purely on CPU with zero weight downloads.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  ALPHAFOLD3, DIALECTS, NUCLEO1, PROTENIX2, dialectFor, featuriserDialect,
} from "../shared/af3/dialect.js";
import { createConfidenceShaders } from "../webgpu/af3/confidence/confidence.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { applyNucleoMsa, applyProtenixMsa } from "../shared/af3/featurise/family-msa.js";
import { contactMapWeights, templateWeights } from "../shared/af3/weights/weights.js";
import {
  applyConstraints, hasContactMap, packContactMapPairs, parseDotBracket,
} from "../shared/af3/featurise/constraints.js";
import {
  MAX_RNA_TEMPLATE_SLOTS, RNA_TEMPLATE_BINS, normalizeRnaTemplateSlots, packRnaTemplateSlot,
  rnaTemplateSlotFromStructure,
} from "../shared/af3/featurise/rna-template.js";
import { rnaTemplateEmbedding } from "../cpu/af3/trunk/template.js";
import { contactMapModule } from "../cpu/af3/trunk/contact-map.js";
import { runTrunk } from "../cpu/af3/trunk/trunk.js";
import { foldBatchWebGl2 } from "../webgl/af3/model/fold-batch.js";
import { MODEL_BUNDLES } from "../shared/bundles/manifests/index.js";
import { MANIFEST as NUCLEO1_MANIFEST } from "../shared/bundles/manifests/nucleo1.js";
import {
  af3TmScores, chainTmInfo, interfaceTmTerm, tmPerBinFor, tmScoreD0, tmScoreRnaD0, tmTermsFromLogits,
} from "../shared/heads/tm-score.js";
import { confidenceJson } from "../fold/output/prediction-results.js";
import { foldAf3 } from "../fold/af3/model.js";

const MG_ION = {
  code: "MG",
  atoms: [{ name: "MG", element: 12, charge: 2, x: 0, y: 0, z: 0 }],
  bonds: [],
};

const SMALL_LIGAND = {
  code: "TST",
  atoms: [
    { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
    { name: "O1", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
    { name: "N1", element: 7, charge: 0, x: 2.1, y: 1.2, z: 0 },
  ],
  bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }],
};

describe("nucleo1 dialect and aliases", () => {
  it("resolves nucleo1 and nucleo_post_casp, and refuses bare nucleo", () => {
    assert.equal(dialectFor("nucleo1"), NUCLEO1);
    assert.equal(dialectFor("nucleo_post_casp"), NUCLEO1);
    assert.throws(() => dialectFor("nucleo"), /no AF3 dialect/);
  });

  it("carries verified overrides over PROTENIX2 and nulls leftover template flags", () => {
    assert.equal(NUCLEO1.pairInitFromSingle, true);
    assert.equal(NUCLEO1.recycleMcDropout, null);
    assert.equal(NUCLEO1.recycleMcDropoutOdds, null);
    assert.equal(NUCLEO1.entityKey, "chain");
    assert.equal(NUCLEO1.familyMsa, "nucleo");
    assert.equal(NUCLEO1.nucleicUnknownRepC1, true);
    assert.equal(NUCLEO1.rnaPtm, true);
    assert.equal(NUCLEO1.defaultRecycles, 9);
    assert.equal(NUCLEO1.defaultSteps, 200);
    assert.equal("noTemplateEmbedder" in NUCLEO1, false);
    assert.equal(NUCLEO1.rnaTemplateEmbedder, true);
    assert.equal(NUCLEO1.contactMapModule, true);
    assert.equal(MODEL_BUNDLES.nucleo1.directory, "./model-nucleo1-cond-int5/");
    assert.equal(MODEL_BUNDLES.nucleo1.release, "nucleo1-cond-int5");
    assert.equal(Object.keys(NUCLEO1_MANIFEST.tensors).length, 484);
    assert.equal(NUCLEO1.constraintFamily, "nucleo");
    assert.equal(NUCLEO1.fusedTemplateEmbedder, false);
    assert.equal(NUCLEO1.fusedTemplateLayout, null);
    assert.equal(NUCLEO1.emptyTemplateAatype, null);
    assert.equal(NUCLEO1.emptyTemplateRestypeColumns, null);
    assert.equal(NUCLEO1.templateMeanOverAllSlots, false);
    assert.equal(NUCLEO1.templateResolvedOnly, false);
    assert.equal(NUCLEO1.templateUncoveredChainGap, false);
    assert.equal(NUCLEO1.protenixTemplateSlots, false);
    assert.equal(NUCLEO1.templateModified, null);
    // Inherited Protenix conventions stay intact
    assert.equal(NUCLEO1.swapTransposedBias, true);
    assert.equal(NUCLEO1.preSymmetrisedPde, true);
    assert.equal(NUCLEO1.protenixScores, true);
    assert.equal(NUCLEO1.padSingleCondUnknownDna, true);
    assert.equal(NUCLEO1.msaNativeSample, true);
  });

  it("gates rnaPtm strictly to NUCLEO1 and preserves undefined calls for non-Nucleo dialects", () => {
    for (const [name, dialect] of Object.entries(DIALECTS)) {
      if (name === "nucleo1") {
        assert.equal(dialect.rnaPtm, true);
        assert.equal(undefined ?? dialect.defaultSteps ?? undefined, 200);
      } else {
        assert.equal(dialect.rnaPtm, false, `${name} must not enable rnaPtm`);
        assert.equal(undefined ?? dialect.defaultSteps ?? undefined, undefined,
          `${name} must resolve default calls to undefined, not null`);
      }
    }
    // Single-variant confidence shader: hasRnaTm=false adds no RNA code/blank line,
    // and hasRnaTm=true is independent of RNA length (no compile-time RNA_TM_PER_BIN table).
    const baseShape = {
      tokens: 16, pairChannels: 128, singleChannels: 384, targetFeatWidth: 447, dense: 24,
      preSymmetrisedPde: true, confidenceCaDgram: false, absentTerms: false, contactTable: false,
    };
    const offsets = {
      logitsLnScale: 0, logitsLnOffset: 128, paeLogitsLnScale: 256, paeLogitsLnOffset: 384,
      leftHalfDistanceLogits: 512, paeLogits: 1024, plddtLnScale: 1536, plddtLnOffset: 1920,
      resolvedLnScale: 2304, resolvedLnOffset: 2688, plddtLogits: 3072, experimentallyResolvedLogits: 4096,
      leftTargetFeat: 0, rightTargetFeat: 0, distogramFeat: 0, distanceFeat: 0,
    };
    const off = createConfidenceShaders({ ...baseShape, hasRnaTm: false }, offsets, offsets, 1e-5, "population", null);
    const on = createConfidenceShaders({ ...baseShape, hasRnaTm: true }, offsets, offsets, 1e-5, "population", null);
    assert.equal(off.pairHeads.includes("tm_rna"), false);
    assert.equal(off.pairHeads.includes("RNA_TM_PER_BIN"), false);
    assert.equal(off.pairHeads.includes("const TM_PER_BIN = array<f32, 64>(") && !off.pairHeads.includes(");\n\nconst W_LN_SCALE"), true,
      "non-RNA pairHeads shader must not inject a blank line before W_LN_SCALE");
    assert.equal(on.pairHeads.includes("rna_d0_sq"), true);
    assert.equal(on.pairHeads.includes("RNA_TM_PER_BIN"), false);
  });
});

describe("nucleo1 featurisation (entityKey, unknown N/DN, DNA, ligands, modified bases)", () => {
  it("splits identical polymer chains into distinct entities while keeping identical ligands grouped", () => {
    const batch = featuriseProtein("GGCCAAUU:GGCCAAUU", {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "rna"],
      ligands: [MG_ION, MG_ION, SMALL_LIGAND],
    });
    // Chain 0 (tokens 0..7) and Chain 1 (tokens 8..15) have identical RNA sequences
    // yet must receive distinct entity_id and sym_id = 1 (1-based JS convention).
    assert.notEqual(batch.entityId[0], batch.entityId[8]);
    assert.equal(batch.symId[0], 1);
    assert.equal(batch.symId[8], 1);
    // The two MG ions (tokens 16 and 17) stay grouped in one entity with sym_id 1 and 2.
    assert.equal(batch.entityId[16], batch.entityId[17]);
    assert.equal(batch.symId[16], 1);
    assert.equal(batch.symId[17], 2);
    // The non-ion ligand (tokens 18..20) gets its own entity.
    assert.notEqual(batch.entityId[18], batch.entityId[16]);
    assert.equal(batch.entityId[18], batch.entityId[20]);
  });

  it("throws on an unknown entityKey instead of silently falling through", () => {
    assert.throws(
      () => featuriseProtein("GGCC", { chainKinds: ["rna"], entityKey: "bogus" }),
      /unknown entityKey/,
    );
  });

  it("uses C1' as representative atom for unknown N/DN under NUCLEO1 and keeps AF3/PROTENIX2 unchanged", () => {
    const nucRna = featuriseProtein("ANUG", { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] });
    const pxRna = featuriseProtein("ANUG", { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] });
    const nucDna = featuriseProtein("ANTG", { ...featuriserDialect(NUCLEO1), chainKinds: ["dna"] });
    const af3Dna = featuriseProtein("ANTG", { ...featuriserDialect(ALPHAFOLD3), chainKinds: ["dna"] });
    // Token 1 is internal N (C1' is slot 12 in RNA_CONFORMERS, slot 11 in DNA_CONFORMERS; P is slot 1).
    const slotOf = (b, tok) => Number(b.tokenAtomsToPseudoBeta.indices[tok]) - tok * b.dense;
    assert.equal(slotOf(nucRna, 1), 12, "NUCLEO1 RNA N rep atom must be C1' (slot 12)");
    assert.equal(slotOf(pxRna, 1), 1, "PROTENIX2 RNA N rep atom stays P (slot 1)");
    assert.equal(slotOf(nucDna, 1), 11, "NUCLEO1 DNA N rep atom must be C1' (slot 11)");
    assert.equal(slotOf(af3Dna, 1), 1, "AF3 DNA N rep atom stays P (slot 1)");
  });

  it("featurises DNA and modified nucleotides cleanly under NUCLEO1", () => {
    const psu = {
      code: "PSU",
      chain: 0,
      position: 1,
      atoms: [
        { name: "P", element: 15, charge: 0, x: 0, y: 0, z: 0 },
        { name: "O5'", element: 8, charge: 0, x: 1.5, y: 0, z: 0 },
        { name: "C5'", element: 6, charge: 0, x: 2.5, y: 1.0, z: 0 },
        { name: "C4'", element: 6, charge: 0, x: 3.5, y: 0.5, z: 1.0 },
        { name: "O4'", element: 8, charge: 0, x: 4.5, y: 1.5, z: 1.0 },
        { name: "C1'", element: 6, charge: 0, x: 5.5, y: 0.5, z: 1.5 },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }],
    };
    const batch = featuriseProtein("GUG:ATCG", {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "dna"],
      modifications: [psu],
    });
    // 2 unmodified RNA residues (G, G) + 6 atomised PSU tokens + 4 DNA residues (A, T, C, G) = 12 tokens.
    assert.equal(batch.tokens, 12, "G + 6-atom PSU + G + 4 DNA must produce exactly 12 tokens");
    assert.deepEqual(Array.from(batch.isRna), [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(batch.isDna), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]);
  });
});

describe("dialect-scoped Nucleo MSA handling (RNA-only + single-protein paired merge)", () => {
  it("processes RNA-only A3M alignments under NUCLEO1 without changing PROTENIX2", () => {
    const seq = "GGGAAACCCUUU";
    const a3m = ">query\nGGGAAACCCUUU\n>hom1\nGGGA-ACCCUUU\n>hom1_dup\nGGGA-ACCCUUU\n>hom2\nGGGAAGCCCUUU\n";
    const nuc = af3BatchFromA3m(seq, a3m, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      msaColumnKinds: Array(seq.length).fill("rna"),
    }).batch;
    const px = af3BatchFromA3m(seq, a3m, {
      ...featuriserDialect(PROTENIX2),
      chainKinds: ["rna"],
      msaColumnKinds: Array(seq.length).fill("rna"),
    }).batch;
    // Nucleo triggers applyNucleoMsa on RNA-only jobs and deduplicates hom1_dup:
    // 1 paired query placeholder + 3 unique unpaired rows = 4 rows; gap at pos 4 has frequency 1/3.
    assert.equal(nuc.sequences, 4);
    assert.equal(nuc.pairedRows, 1);
    assert.ok(Math.abs(nuc.profile[4 * 31 + 21] - 1 / 3) < 1e-6);
    assert.ok(Math.abs(nuc.profile[5 * 31 + 23] - 1 / 3) < 1e-6, "G (AF3 code 23) at pos 5 has 1/3 frequency");
    // Protenix-2 keeps its shipped behavior (applyProtenixMsa returns false on RNA-only, so hom1_dup stays: 5 rows, 1/2 gap freq).
    const testBatch = featuriseProtein(seq, { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] });
    assert.equal(applyProtenixMsa(testBatch, [{ sequence: seq, kind: "rna", paired: "", unpaired: a3m }]), false);
    assert.equal(px.sequences, 5);
    assert.ok(Math.abs(px.profile[4 * 31 + 21] - 0.5) < 1e-6);
  });

  it("merges paired rows AFTER unpaired rows on single-protein / homomer targets, and never on heteromers", () => {
    const seqA = "ACDEFGHIKLMN";
    const seqB = "QRSTVWYACDEF";
    const unpairedA = `>q\n${seqA}\n>u1\nACDEFGHIKLMQ\n`;
    const pairedA = `>q\n${seqA}\n>p1\nACDEFGHIKLMR\n`;
    const unpairedB = `>q\n${seqB}\n>ub1\nQRSTVWYACDEG\n`;
    const pairedB = `>q\n${seqB}\n>pb1\nQRSTVWYACDEH\n`;

    // 1) Single protein: Nucleo puts unpaired FIRST (u1 then p1); Protenix puts paired FIRST (p1 then u1).
    const bNucSingle = featuriseProtein(seqA, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bNucSingle, [{ sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA }]), true);
    const bPxSingle = featuriseProtein(seqA, featuriserDialect(PROTENIX2));
    assert.equal(applyProtenixMsa(bPxSingle, [{ sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA }]), true);
    // Row 0 is query (N=2), Row 1 is unpaired query or u1/p1 (pairedRows=1 is query row).
    // Last token index = 11: Q=5, R=1 in AA order ARNDCQEGHILKMFPSTWYV.
    // Check row 2 (first non-query unpaired row): Nucleo has u1 (Q=5), Protenix has p1 (R=1)!
    assert.equal(bNucSingle.msa[2 * 12 + 11], 5, "Nucleo single-protein merge puts unpaired row u1 (Q) before paired p1 (R)");
    assert.equal(bNucSingle.msa[3 * 12 + 11], 1, "Nucleo single-protein merge appends paired row p1 (R) after u1");
    assert.equal(bPxSingle.msa[2 * 12 + 11], 1, "Protenix msa_pair_as_unpair puts paired row p1 (R) first");
    assert.equal(bPxSingle.msa[3 * 12 + 11], 5, "Protenix puts unpaired row u1 (Q) after paired p1");

    // 2) Protein heteromer: Nucleo keeps paired rows OUT of unpaired profile; Protenix mixes paired into unpaired profile!
    const bNucHet = featuriseProtein(`${seqA}:${seqB}`, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bNucHet, [
      { sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA },
      { sequence: seqB, kind: "protein", paired: pairedB, unpaired: unpairedB },
    ]), true);
    const bPxHet = featuriseProtein(`${seqA}:${seqB}`, featuriserDialect(PROTENIX2));
    assert.equal(applyProtenixMsa(bPxHet, [
      { sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA },
      { sequence: seqB, kind: "protein", paired: pairedB, unpaired: unpairedB },
    ]), true);
    // Under Nucleo, unpaired profile for chain A token 11 sees ONLY [N, Q] -> R (index 1) has prob 0.0!
    // Under Protenix, msa_pair_as_unpair mixed p1 (R) into unpaired -> R has prob 1/3!
    assert.equal(bNucHet.profile[11 * 31 + 1], 0, "Nucleo heteromer profile excludes paired-only row R");
    assert.ok(Math.abs(bPxHet.profile[11 * 31 + 1] - 1 / 3) < 1e-6, "Protenix heteromer profile includes paired row R");

    // 3) Misfit paired MSA on single protein is safely ignored by Nucleo (not merged).
    const bMisfit = featuriseProtein(seqA, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bMisfit, [
      { sequence: seqA, kind: "protein", paired: ">wrong\nAAAAAAAAAAAA\n>p1\nACDEFGHIKLMR\n", unpaired: unpairedA },
    ]), true);
    assert.equal(bMisfit.profile[11 * 31 + 1], 0, "misfit paired block is not merged");
  });
});

describe("US-align RNA d0 and ptm_rna (parity with Nucleo tests/test_ptm_rna.py)", () => {
  it("matches upstream calculate_normalization_rna exact values", () => {
    assert.deepEqual(
      [5, 12, 16, 20, 24, 29].map(tmScoreRnaD0),
      [0.3, 0.4, 0.5, 0.6, 0.7, 0.7],
    );
    assert.ok(Math.abs(tmScoreRnaD0(100) - (0.6 * Math.sqrt(99.5) - 2.5)) < 1e-12);
  });

  it("matches sub-matrix RNA pTM on mixed RNA+protein logits and keeps chainTmInfo/interfaceTmTerm intact", () => {
    const n = 10;
    const k = 6; // first 6 tokens RNA, last 4 protein
    const bins = 64;
    const centres = Float64Array.from({ length: bins }, (_, b) => (32 / bins) * (b + 0.5));
    // Deterministic pseudo-random logits
    const logits = new Float32Array(n * n * bins);
    for (let idx = 0; idx < logits.length; idx += 1) {
      logits[idx] = Math.sin(idx * 0.13 + 0.7) * 2.0;
    }
    const asymId = Int32Array.from({ length: n }, (_, i) => (i < k ? 1 : 2));
    const seqMask = Float32Array.from({ length: n }, () => 1);
    const isRna = Float32Array.from({ length: n }, (_, i) => (i < k ? 1 : 0));
    const frame = Uint8Array.from({ length: n }, () => 1);

    const info = chainTmInfo(asymId, seqMask, centres);
    // interfaceTmTerm must remain valid on unmodified chainTmInfo layout
    const ifaceRef = interfaceTmTerm(logits, n, info);

    const terms = tmTermsFromLogits(
      logits, n,
      tmPerBinFor(centres, tmScoreD0(n)),
      info,
      tmPerBinFor(centres, tmScoreRnaD0(k)),
    );
    assert.equal(terms.interface.length, ifaceRef.length);
    for (let i = 0; i < ifaceRef.length; i += 1) {
      assert.ok(Math.abs(terms.interface[i] - ifaceRef[i]) < 1e-6);
    }

    const mixed = af3TmScores({
      tmAdjusted: terms.adjusted, tmInterface: terms.interface, tmRna: terms.rna,
      isRna, tokens: n, asymId, seqMask, frame,
    });

    // Compare against scoring ONLY the k x k RNA sub-matrix directly with RNA d0(k)
    const subLogits = new Float32Array(k * k * bins);
    for (let i = 0; i < k; i += 1) {
      for (let j = 0; j < k; j += 1) {
        subLogits.set(
          logits.subarray((i * n + j) * bins, (i * n + j + 1) * bins),
          (i * k + j) * bins,
        );
      }
    }
    const subTerms = tmTermsFromLogits(
      subLogits, k,
      tmPerBinFor(centres, tmScoreRnaD0(k)),
      chainTmInfo(asymId.subarray(0, k), seqMask.subarray(0, k), centres),
    );
    const subScores = af3TmScores({
      tmAdjusted: subTerms.adjusted, tmInterface: subTerms.interface,
      tokens: k, asymId: asymId.subarray(0, k), seqMask: seqMask.subarray(0, k),
      frame: frame.subarray(0, k),
    });
    assert.ok(Number.isFinite(mixed.ptmRna));
    assert.ok(Math.abs(mixed.ptmRna - subScores.ptm) < 1e-12,
      `mixed ptmRna (${mixed.ptmRna}) must equal RNA sub-matrix ptm (${subScores.ptm})`);
    assert.notEqual(mixed.ptm, mixed.ptmRna, "protein-d0 global pTM and RNA-d0 ptmRna must diverge");

    // Protein-only omits ptmRna (undefined, deliberate divergence from upstream 0.0)
    const protOnly = af3TmScores({
      tmAdjusted: terms.adjusted, tmInterface: terms.interface,
      tokens: n, asymId, seqMask, frame,
    });
    assert.equal(protOnly.ptmRna, undefined);

    // confidenceJson writes ptm_rna only when present and finite
    const withRna = JSON.parse(confidenceJson("GGGGAA", { plddt: [80, 81, 82, 83, 84, 85], meanPlddt: 82.5, ptm: 0.7, ptmRna: mixed.ptmRna }));
    const withoutRna = JSON.parse(confidenceJson("ACDEFG", { plddt: [80, 81, 82, 83, 84, 85], meanPlddt: 82.5, ptm: 0.7 }));
    assert.equal(withRna.ptm_rna, mixed.ptmRna);
    assert.equal("ptm_rna" in withoutRna, false);
  });
});

describe("conditioning bundle loader, backward compatibility, and refusal", () => {
  it("loads RnaTemplateEmbedder and ContactMapModule from full nucleo1 manifest and stays compatible with core-only bundles", async () => {
    const emptyStore = { manifest: { tensors: {} } };
    const fusedStore = { manifest: { tensors: { "diffuser/evoformer/template_embedding/a_proj/weights": { shape: [108, 64] } } } };
    const fullStore = {
      manifest: NUCLEO1_MANIFEST,
      shape: (name) => NUCLEO1_MANIFEST.tensors[name].shape,
    };

    // Older PR #1 core-only nucleo1 bundle (no conditioning tensors) returns null cleanly
    assert.equal(await templateWeights(emptyStore, NUCLEO1, { shapesOnly: true }), null);
    assert.equal(await contactMapWeights(emptyStore, NUCLEO1, { shapesOnly: true }), null);

    // Full PR #2 nucleo1 manifest loads both modules with exact shapes
    const rnaTpl = await templateWeights(fullStore, NUCLEO1, { shapesOnly: true });
    assert.equal(rnaTpl.rnaTemplate, true);
    assert.equal(rnaTpl.channels, 128);
    assert.equal(rnaTpl.targetFeatWidth, 447);
    assert.equal(rnaTpl.distanceBins, 39);
    assert.equal(rnaTpl.blocks.length, 2);

    const cm = await contactMapWeights(fullStore, NUCLEO1, { shapesOnly: true });
    assert.equal(cm.pairChannels, 128);
    assert.equal(cm.singleChannels, 384);
    assert.equal(cm.targetFeatWidth, 447);
    assert.equal(cm.contactFeatures, 5);
    assert.equal(cm.blocks.length, 4);

    // Dialect/bundle mismatches still fail loudly
    await assert.rejects(
      () => templateWeights(emptyStore, PROTENIX2, { shapesOnly: true }),
      /carries no template embedder/,
    );
    await assert.rejects(
      () => templateWeights(fusedStore, NUCLEO1, { shapesOnly: true }),
      /does not match/,
    );
    await assert.rejects(
      () => templateWeights(fullStore, PROTENIX2, { shapesOnly: true }),
      /rnaTemplateEmbedder/,
    );
    await assert.rejects(
      () => contactMapWeights(fullStore, PROTENIX2, { shapesOnly: true }),
      /contactMapModule/,
    );
  });

  it("refuses user-supplied templates or secondary structure in foldAf3, CPU runTrunk, and WebGL2 foldBatchWebGl2 when bundle lacks conditioning weights", async () => {
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        templates: [{ text: "ATOM ...", chain: 0 }],
        weights: { trunk: { dialect: NUCLEO1, template: null } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /has no template embedder/,
    );
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        secondaryStructure: "(((...)))",
        weights: { trunk: { dialect: NUCLEO1, template: null, contactMap: null } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /has no contact_map_module/,
    );
    // CPU runTrunk refuses conditioning on a core-only weight store (template: null / contactMap: null)
    const { batch: ssBatch } = af3BatchFromA3m("GGGAAACCC", null, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], secondaryStructure: "(((...)))",
    });
    const fakeSlot = { coords: new Float32Array(ssBatch.tokens * 3), mask: new Float32Array(ssBatch.tokens).fill(1) };
    assert.throws(
      () => runTrunk({ ...ssBatch, templateSlots: [fakeSlot] }, { template: null, contactMap: null }, NUCLEO1),
      /has no template embedder/,
    );
    assert.throws(
      () => runTrunk(ssBatch, { template: null, contactMap: null }, NUCLEO1),
      /has no contact_map_module/,
    );
    // WebGL2 foldBatchWebGl2 refuses conditioning on a core-only weight store before touching GL
    await assert.rejects(
      () => foldBatchWebGl2(ssBatch, { trunk: { dialect: NUCLEO1, template: null, contactMap: null } },
        { steps: 1, templateSlots: [fakeSlot] }),
      /has no template embedder/,
    );
    await assert.rejects(
      () => foldBatchWebGl2(ssBatch, { trunk: { dialect: NUCLEO1, template: null, contactMap: null } }, { steps: 1 }),
      /has no contact_map_module/,
    );
    // Nucleo refuses > MAX_RNA_TEMPLATE_SLOTS templates upfront in foldAf3
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        templates: Array.from({ length: MAX_RNA_TEMPLATE_SLOTS + 1 }, () => ({ text: "ATOM ...", chain: 0 })),
        weights: { trunk: { dialect: NUCLEO1, template: { rnaTemplate: true }, contactMap: {} } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /at most 4 RNA template slots/,
    );
  });
});

describe("ContactMapModule dot-bracket parser and constraints (nucleo1)", () => {
  it("parses standard brackets, crossing pseudoknots (([)] [] {} <> Aa Bb), whitespace, and unambiguous : / & separators", () => {
    // Minimal crossing pseudoknot ([)]
    assert.deepEqual(parseDotBracket("([)]", [4]), [
      [{ chain: 0, index: 0 }, { chain: 0, index: 2 }],
      [{ chain: 0, index: 1 }, { chain: 0, index: 3 }],
    ]);

    const pk = parseDotBracket("((..[[..))..]]", [14]);
    assert.deepEqual(pk, [
      [{ chain: 0, index: 1 }, { chain: 0, index: 8 }],
      [{ chain: 0, index: 0 }, { chain: 0, index: 9 }],
      [{ chain: 0, index: 5 }, { chain: 0, index: 12 }],
      [{ chain: 0, index: 4 }, { chain: 0, index: 13 }],
    ]);

    // Whitespace / newlines stripped cleanly
    assert.deepEqual(parseDotBracket(" ((.. \n ..)) \t", [8]), parseDotBracket("((....))", [8]));

    const letters = parseDotBracket("AA.{.<.aa.}.>.", [14]);
    assert.equal(letters.length, 4);

    // Inter-chain duplex via ":" and "&"
    const duplexColon = parseDotBracket("((((:))))", [4, 4]);
    const duplexAmp = parseDotBracket("((((&))))", [4, 4]);
    assert.deepEqual(duplexColon, duplexAmp);
    assert.deepEqual(duplexColon, [
      [{ chain: 0, index: 3 }, { chain: 1, index: 0 }],
      [{ chain: 0, index: 2 }, { chain: 1, index: 1 }],
      [{ chain: 0, index: 1 }, { chain: 1, index: 2 }],
      [{ chain: 0, index: 0 }, { chain: 1, index: 3 }],
    ]);

    // Chain map form
    const mapPairs = parseDotBracket({ A: "((..))", B: "((..))" }, [6, 6]);
    assert.equal(mapPairs.length, 4);
  });

  it("rejects malformed dot-bracket strings and ambiguous ':' loudly", () => {
    assert.throws(() => parseDotBracket("((..)", [5]), /unclosed/);
    assert.throws(() => parseDotBracket("((..)))", [7]), /unbalanced/);
    assert.throws(() => parseDotBracket("((..])", [6]), /unbalanced/);
    assert.throws(() => parseDotBracket("((..))", [8]), /6 characters for 8 residues/);
    assert.throws(() => parseDotBracket("((?!))", [6]), /unknown character/);
    // ':' is unambiguously a chain separator only (never an unpaired symbol):
    // 1) Single-chain ':' is rejected as unknown character
    assert.throws(() => parseDotBracket("((..:..))", [9]), /unknown character ":"/);
    // 2) Off-by-one multi-chain ':' (length 21 === 10 + 11) must NOT shift chain 2 silently
    assert.throws(() => parseDotBracket("(((((....):(((((.....", [10, 11]), /chain 1: 10 characters for 11 residues/);
    // 3) Mixed ':' and '&' splits on both separators and rejects segment count mismatch
    assert.throws(() => parseDotBracket("((..:..))&....", [9, 4]), /3 chain segment\(s\) for 2 polymer chains/);
  });

  it("treats empty and whitespace-only secondaryStructure as absent on both Nucleo and non-Nucleo models", () => {
    for (const empty of ["", "   \n\t ", ["", "  "], { A: "  " }]) {
      const { batch: pxBatch } = af3BatchFromA3m("GGCC", null, {
        ...featuriserDialect(PROTENIX2), chainKinds: ["rna"], secondaryStructure: empty,
      });
      assert.equal(hasContactMap(pxBatch), false);
      const { batch: nucBatch } = af3BatchFromA3m("GGCC", null, {
        ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], secondaryStructure: empty,
      });
      assert.equal(hasContactMap(nucBatch), false);
    }
  });

  it("validates contactMatrix finiteness, symmetry, diagonal, self-contact, and integer asym", () => {
    const baseOpts = { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] };
    const n = 4;
    // Upper-triangle contactMatrix is mirrored symmetrically
    const cmTri = new Float32Array(n * n);
    const maskTri = new Float32Array(n * n);
    cmTri[0 * n + 3] = -1.0;
    maskTri[0 * n + 3] = 1;
    const { batch: mirrored } = af3BatchFromA3m("GGCC", null, {
      ...baseOpts,
      constraints: [{ kind: "contactMatrix", contactMap: cmTri, contactMapMask: maskTri }],
    });
    assert.equal(mirrored.contactMap[0 * n + 3], -1.0);
    assert.equal(mirrored.contactMap[3 * n + 0], -1.0);
    assert.equal(mirrored.contactMapMask[3 * n + 0], 1);

    // NaN in contactMatrix value or mask throws
    const cmNan = new Float32Array(n * n);
    const maskOk = new Float32Array(n * n);
    cmNan[0 * n + 3] = Number.NaN;
    maskOk[0 * n + 3] = 1;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: cmNan, contactMapMask: maskOk }],
      }),
      /non-finite/,
    );
    const maskNan = new Float32Array(n * n);
    maskNan[1] = Number.NaN;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: new Float32Array(n * n), contactMapMask: maskNan }],
      }),
      /non-finite/,
    );
    assert.throws(() => packContactMapPairs(cmNan, maskOk, n), /non-finite/);

    // Conflicting asymmetric contactMatrix throws
    const cmAsym = new Float32Array(n * n);
    const maskAsym = new Float32Array(n * n);
    cmAsym[0 * n + 3] = 1.0;
    cmAsym[3 * n + 0] = -1.0;
    maskAsym[0 * n + 3] = 1;
    maskAsym[3 * n + 0] = 1;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: cmAsym, contactMapMask: maskAsym }],
      }),
      /asymmetric/,
    );

    // Diagonal contactMatrix entry throws
    const cmDiag = new Float32Array(n * n);
    const maskDiag = new Float32Array(n * n);
    cmDiag[0] = 1.0;
    maskDiag[0] = 1;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: cmDiag, contactMapMask: maskDiag }],
      }),
      /diagonal/,
    );

    // Self-contact i === j throws
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts,
        constraints: [{ kind: "contact", token1: { asym: 0, residue: 2 }, token2: { asym: 0, residue: 2 }, weight: 1.0 }],
      }),
      /self-contact/,
    );

    // Non-integer asym throws for both secondaryStructure and contact
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts,
        constraints: [{ kind: "secondaryStructure", asym: 0.5, dotBracket: "(..)" }],
      }),
      /must be an integer/,
    );
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts,
        constraints: [{ kind: "contact", token1: { asym: 0.5, residue: 1 }, token2: { asym: 0, residue: 2 }, weight: 1.0 }],
      }),
      /non-negative integer/,
    );
  });

  it("applies secondaryStructure and signed contacts to nucleo1 batches and refuses non-Nucleo models", () => {
    const { batch } = af3BatchFromA3m("GGCGAAAACGCC", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      secondaryStructure: "((((....))))",
      constraints: [
        { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 0, residue: 6 }, weight: -1.0 },
        { kind: "contact", token1: { asym: 0, residue: 2 }, token2: { asym: 0, residue: 7 }, weight: 0.0 },
      ],
    });
    assert.equal(hasContactMap(batch), true);
    const n = batch.tokens;
    // Canonical base pairs symmetric +1.0
    assert.equal(batch.contactMap[0 * n + 11], 1.0);
    assert.equal(batch.contactMap[11 * n + 0], 1.0);
    assert.equal(batch.contactMapMask[0 * n + 11], 1);
    // Negative far-apart pair
    assert.equal(batch.contactMap[0 * n + 5], -1.0);
    assert.equal(batch.contactMapMask[0 * n + 5], 1);
    // Known in-between (0.0 with mask=1)
    assert.equal(batch.contactMap[1 * n + 6], 0.0);
    assert.equal(batch.contactMapMask[1 * n + 6], 1);
    // Unknown pair stays 0/0
    assert.equal(batch.contactMapMask[0 * n + 1], 0);

    const packed = packContactMapPairs(batch.contactMap, batch.contactMapMask, n);
    assert.equal(packed.length, n * n * 2);
    assert.equal(packed[(0 * n + 5) * 2], -1.0);
    assert.equal(packed[(0 * n + 5) * 2 + 1], 1.0);

    // Non-Nucleo model refuses secondaryStructure
    assert.throws(
      () => af3BatchFromA3m("GGCGAAAACGCC", null, {
        ...featuriserDialect(PROTENIX2),
        chainKinds: ["rna"],
        secondaryStructure: "((((....))))",
      }),
      /not trained/,
    );
    // Unpaired-only dot-bracket leaves contactMap inactive (exact no-op)
    const { batch: unpaired } = af3BatchFromA3m("GGGG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      secondaryStructure: "....",
    });
    assert.equal(hasContactMap(unpaired), false);
    assert.equal(contactMapModule(unpaired, null, NUCLEO1), null);
  });
});

describe("RnaTemplateEmbedder C1' featurisation and strict binning (nucleo1)", () => {
  const MINI_PDB = [
    "ATOM      1  C1'   G A   1       0.000   0.000   0.000  1.00 90.00           C",
    "ATOM      2  C1'   C A   2       3.250   0.000   0.000  1.00 90.00           C",
    "ATOM      3  C1'   A A   3       4.500   0.000   0.000  1.00 90.00           C",
    "ATOM      4  C1'   U A   4       5.000   0.000   0.000  1.00 90.00           C",
    "ATOM      5  C1'   G A   5      52.000   0.000   0.000  1.00 90.00           C",
  ].join("\n");

  const MINI_CIF = [
    "data_mini",
    "loop_",
    "_atom_site.group_PDB",
    "_atom_site.auth_atom_id",
    "_atom_site.auth_comp_id",
    "_atom_site.auth_asym_id",
    "_atom_site.auth_seq_id",
    "_atom_site.Cartn_x",
    "_atom_site.Cartn_y",
    "_atom_site.Cartn_z",
    "_atom_site.occupancy",
    "ATOM \"C1'\" G A 1 0.0 0.0 0.0 1.0",
    "ATOM \"C1'\" C A 2 3.25 0.0 0.0 1.0",
    "ATOM \"C1'\" A A 3 4.5 0.0 0.0 1.0",
    "ATOM \"C1'\" U A 4 5.0 0.0 0.0 1.0",
    "ATOM \"C1'\" G A 5 52.0 0.0 0.0 1.0",
  ].join("\n");

  it("extracts identical C1' slots from PDB and mmCIF, supports partial ranges, and enforces strict open-interval bins", () => {
    const { batch } = af3BatchFromA3m("GCAUG", null, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] });
    const slotPdb = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A" });
    const slotCif = rnaTemplateSlotFromStructure(MINI_CIF, batch, { chain: "A" });
    assert.equal(slotPdb.covered, 5);
    assert.deepEqual(Array.from(slotPdb.coords), Array.from(slotCif.coords));
    assert.deepEqual(Array.from(slotPdb.mask), [1, 1, 1, 1, 1]);

    // Partial/masked slot via ranges
    const partial = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", ranges: [[1, 3]] });
    assert.equal(partial.covered, 3);
    assert.deepEqual(Array.from(partial.mask), [1, 1, 1, 0, 0]);

    // Strict open-interval binning: (lower, upper) with lower=3.25+1.25*b, upper=4.50+1.25*b
    const packed = packRnaTemplateSlot(slotPdb, 5);
    const pairBin = (i, j) => packed[(i * 5 + j) * 2];
    const pairDist = (i, j) => packed[(i * 5 + j) * 2 + 1];
    // Diagonal 0.0 -> bin 0 (no bin)
    assert.equal(pairBin(0, 0), 0);
    assert.equal(pairDist(0, 0), 0);
    // Exact lower edge 3.25 -> bin 0 (strict >)
    assert.equal(pairBin(0, 1), 0);
    assert.ok(Math.abs(pairDist(0, 1) - 3.25) < 1e-6);
    // Exact boundary 4.50 -> bin 0 (neither < 4.50 nor > 4.50!)
    assert.equal(pairBin(0, 2), 0);
    // Interior 5.00 lies in bin 1: (4.50, 5.75) -> binPlusOne = 2
    assert.equal(pairBin(0, 3), 2);
    // Exact upper end 52.00 -> bin 0 (strict < 52.0)
    assert.equal(pairBin(0, 4), 0);
    // Interior 52.0 - 5.0 = 47.0 -> bin floor((47 - 3.25)/1.25) = 35: (47.0 is exact lower edge 3.25+1.25*35=47.0 -> 0!)
    assert.equal(pairBin(3, 4), 0);
    // 52.0 - 3.25 = 48.75 -> (48.25? 3.25+1.25*36=48.25, upper=49.50 -> bin 36 -> binPlusOne = 37)
    assert.equal(pairBin(1, 4), 37);
    assert.equal(RNA_TEMPLATE_BINS, 39);

    // Empty slots -> exact no-op; empty all-masked slots dropped by normalizeRnaTemplateSlots
    assert.equal(rnaTemplateEmbedding({ tokens: 5, slots: [] }, null, NUCLEO1), null);
    const emptySlot = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "Z", allowEmpty: true });
    assert.equal(emptySlot.covered, 0);
    assert.deepEqual(normalizeRnaTemplateSlots([emptySlot], 5), []);
    assert.equal(normalizeRnaTemplateSlots([slotPdb, emptySlot], 5).length, 1);

    // Flat plain-object residueMap works identically to Map; unmatched non-empty residueMap throws
    const flatObj = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: { 1: 5, 2: 4 } });
    const flatMap = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: new Map([[1, 5], [2, 4]]) });
    assert.equal(flatObj.covered, 2);
    assert.deepEqual(Array.from(flatObj.coords), Array.from(flatMap.coords));
    assert.deepEqual(Array.from(flatObj.mask), [1, 1, 0, 0, 0]);
    assert.equal(flatObj.coords[0], 52.0);
    assert.equal(flatObj.coords[3], 5.0);
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: { 99: 100 } }),
      /residueMap matched 0 tokens/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: { Z: { 1: 1 } } }),
      /residueMap matched 0 tokens/,
    );

    // Legacy C1* atom name accepted in both PDB and mmCIF
    const legacyPdb = MINI_PDB.replaceAll("C1'", "C1*");
    const legacyCif = MINI_CIF.replaceAll("C1'", "C1*");
    const slotLegacyPdb = rnaTemplateSlotFromStructure(legacyPdb, batch, { chain: "A" });
    const slotLegacyCif = rnaTemplateSlotFromStructure(legacyCif, batch, { chain: "A" });
    assert.equal(slotLegacyPdb.covered, 5);
    assert.deepEqual(Array.from(slotLegacyPdb.coords), Array.from(slotPdb.coords));
    assert.deepEqual(Array.from(slotLegacyCif.coords), Array.from(slotPdb.coords));

    // Refuses 0-mapped template, malformed slot shapes, non-finite coords/mask, and > MAX_RNA_TEMPLATE_SLOTS
    assert.throws(() => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "Z" }), /mapped 0 tokens/);
    assert.throws(() => normalizeRnaTemplateSlots([{ coords: new Float32Array(3), mask: new Float32Array(5) }], 5), /coords length/);
    const nanCoords = Float32Array.from(slotPdb.coords);
    nanCoords[0] = Number.NaN;
    assert.throws(() => normalizeRnaTemplateSlots([{ coords: nanCoords, mask: slotPdb.mask }], 5), /non-finite/);
    const nanMask = Float32Array.from(slotPdb.mask);
    nanMask[2] = Number.NaN;
    assert.throws(() => normalizeRnaTemplateSlots([{ coords: slotPdb.coords, mask: nanMask }], 5), /non-finite/);
    assert.throws(
      () => normalizeRnaTemplateSlots(Array.from({ length: MAX_RNA_TEMPLATE_SLOTS + 1 }, () => slotPdb), 5),
      /at most 4 RNA template slots/,
    );
  });
});
