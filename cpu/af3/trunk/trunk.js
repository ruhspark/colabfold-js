/**
 * AF3's whole trunk, on the CPU: embedder, both stacks, and the distogram head.
 *
 *     embed  ->  4 x msaBlock  ->  48 x pairformerBlock  ->  distogramHead
 *
 * This is the assembly, not new arithmetic - every piece is checked
 * individually by the scripts in tools/oracle. What it adds is the thing no
 * per-piece check can show: that the pieces fit in the order AF3 runs them, and
 * that fifty-two blocks of a residual stack do not turn a correct block into a
 * wrong answer.
 *
 * 🔴 STILL STUBBED, and the caller has to supply both: `targetFeat`, whose 384
 * atom-derived columns need the atom transformer encoder, and the template
 * embedding, which contributes even when every template slot is empty. See
 * embedder.js.
 */
import { embed } from "./embedder.js";
import { msaBlock } from "./msa.js";
import { pairformerBlock } from "./pairformer.js";
import { linear } from "./pairformer.js";
import { rnaTemplateEmbedding } from "./template.js";
import { contactMapModule } from "./contact-map.js";
import { hasContactMap } from "../../../shared/af3/featurise/constraints.js";
import { af3ContactBins } from "../../../shared/af3/featurise/contact-classes.js";

const FIRST_BREAK = 2.3125;
const LAST_BREAK = 21.6875;
const NUM_BINS = 64;
const CONTACT_THRESHOLD = 8.0 + 1e-3;

/** The distogram bin edges: 63 of them, evenly spaced. */
export function binEdges() {
  const breaks = new Float32Array(NUM_BINS - 1);
  for (let index = 0; index < NUM_BINS - 1; index += 1) {
    breaks[index] = FIRST_BREAK
      + (LAST_BREAK - FIRST_BREAK) * index / (NUM_BINS - 2);
  }
  return breaks;
}

/**
 * The distogram head: logits, and the contact probability read off them.
 *
 * 🔴 THE HEAD IS SYMMETRISED BY A SUM, NOT A MEAN. AF3 computes one half and
 * adds its transpose, so the logits are twice the size a mean would give -
 * which is not a rescaling once a softmax sees them. (chai-1's post-hoc head
 * does use a mean, and swapping the two silently sharpens or flattens every
 * contact probability.)
 */
export function distogramHead(pair, pairMask, tokens, pairChannels, weights,
                              contactClasses) {
  const half = linear(pair, tokens * tokens, pairChannels, NUM_BINS,
                      weights.halfLogits, weights.halfLogitsBias ?? null);
  const logits = new Float32Array(tokens * tokens * NUM_BINS);
  for (let i = 0; i < tokens; i += 1) {
    for (let j = 0; j < tokens; j += 1) {
      const forward = (i * tokens + j) * NUM_BINS;
      const backward = (j * tokens + i) * NUM_BINS;
      for (let b = 0; b < NUM_BINS; b += 1) {
        logits[forward + b] = half[forward + b] + half[backward + b];
      }
    }
  }

  // ...the bins that count as contact: every one whose TOP edge is at or below
  // 8 A. The last bin's top is extrapolated by one spacing, since the 63 breaks
  // describe 64 bins and the final one is open-ended.
  const breaks = binEdges();
  if (contactClasses === undefined || contactClasses.length !== tokens) {
    throw new Error("the distogram head needs contactClasses, one per token");
  }
  const contactBins = af3ContactBins(contactClasses, tokens, breaks);

  const contactProbs = new Float32Array(tokens * tokens);
  for (let index = 0; index < tokens * tokens; index += 1) {
    const base = index * NUM_BINS;
    let largest = -Infinity;
    for (let b = 0; b < NUM_BINS; b += 1) {
      if (logits[base + b] > largest) largest = logits[base + b];
    }
    let total = 0;
    let contact = 0;
    for (let b = 0; b < NUM_BINS; b += 1) {
      const probability = Math.exp(logits[base + b] - largest);
      total += probability;
      if (b < contactBins[index]) contact += probability;
    }
    contactProbs[index] = pairMask[index] * (contact / total);
  }
  return { logits, contactProbs, binEdges: breaks };
}

/**
 * The whole trunk.
 *
 * @param {object} input     see embedder.js, plus pairMask/seqMask
 * @param {object} weights   `{embedder, msaBlocks[], pairformerBlocks[], distogram}`
 * @param {{swapTransposedBias: boolean}} dialect
 * @param {(stage: string, index: number, state: object) => void} [onBlock]
 */
export function runTrunk(input, weights, dialect, onBlock) {
  const { tokens, pairMask, seqMask, msaMask, sequences } = input;
  const hasRnaTemplates = (input.templateSlots?.length ?? 0) > 0;
  if (hasRnaTemplates && (weights.template === null || weights.template === undefined)) {
    throw new Error("this model bundle has no template embedder and cannot accept template slots");
  }
  if (hasContactMap(input) && (weights.contactMap === null || weights.contactMap === undefined)) {
    throw new Error("this model bundle has no contact_map_module and cannot accept secondary structure or contact constraints");
  }
  const embedded = embed(input, weights.embedder);

  let pairAfterTemplate = embedded.pair;
  if (weights.template?.rnaTemplate === true) {
    const tplDelta = rnaTemplateEmbedding(
      { tokens, pair: embedded.pair, pairMask, targetFeat: input.targetFeat, templateSlots: input.templateSlots },
      weights.template, dialect);
    if (tplDelta !== null) {
      pairAfterTemplate = Float32Array.from(embedded.pair);
      for (let i = 0; i < pairAfterTemplate.length; i += 1) pairAfterTemplate[i] += tplDelta[i];
    }
    if (onBlock) onBlock("template", 0, { pair: pairAfterTemplate, single: embedded.single });
  }

  let msaState = {
    msa: embedded.msa, pair: pairAfterTemplate, msaMask, pairMask, sequences, tokens,
  };
  for (let index = 0; index < weights.msaBlocks.length; index += 1) {
    const next = msaBlock(msaState, weights.msaBlocks[index], dialect);
    msaState = { ...msaState, msa: next.msa, pair: next.pair };
    if (onBlock) onBlock("msa", index, msaState);
  }

  // 🔴 boltz2 ADDS THE PRE-MSA PAIR BACK; see `msaDoubleAddPair` in dialect.js.
  // Its MSAModule returns the updated z and its caller adds z to that, so what
  // reaches the pairformer is `2 * z_in + delta`.
  let afterMsa = msaState.pair;
  if (dialect?.msaDoubleAddPair === true) {
    afterMsa = Float32Array.from(afterMsa);
    for (let index = 0; index < afterMsa.length; index += 1) {
      afterMsa[index] += pairAfterTemplate[index];
    }
  }

  let singleAfterMsa = embedded.single;
  if (hasContactMap(input)) {
    if (weights.contactMap === null || weights.contactMap === undefined) {
      throw new Error("this model bundle has no contact_map_module and cannot accept secondary structure or contact constraints");
    }
    const cmOut = contactMapModule({
      tokens, pair: afterMsa, single: singleAfterMsa, targetFeat: input.targetFeat,
      contactMap: input.contactMap, contactMapMask: input.contactMapMask, pairMask, seqMask,
    }, weights.contactMap, dialect);
    if (cmOut !== null) {
      afterMsa = Float32Array.from(afterMsa);
      for (let i = 0; i < afterMsa.length; i += 1) afterMsa[i] += cmOut.dz[i];
      singleAfterMsa = Float32Array.from(singleAfterMsa);
      for (let i = 0; i < singleAfterMsa.length; i += 1) singleAfterMsa[i] += cmOut.ds[i];
    }
    if (onBlock) onBlock("contact", 0, { pair: afterMsa, single: singleAfterMsa });
  }

  let state = {
    pair: afterMsa, single: singleAfterMsa, pairMask, seqMask, tokens,
  };
  for (let index = 0; index < weights.pairformerBlocks.length; index += 1) {
    const next = pairformerBlock(state, weights.pairformerBlocks[index], dialect);
    state = { ...state, pair: next.pair, single: next.single };
    if (onBlock) onBlock("pairformer", index, state);
  }

  return {
    pair: state.pair,
    single: state.single,
    ...distogramHead(state.pair, pairMask, tokens,
                     weights.embedder.pairChannels, weights.distogram,
                     input.contactClasses),
  };
}
