/**
 * Nucleo's RnaTemplateEmbedder on WebGL2 (Supplementary Algorithm 3, `empty_returns_zero=True`).
 *
 * Exact no-op when no RNA template slots are supplied. Reuses `pairHalf` from pairformer-block.js.
 */
import { ONE_TARGET, PRELUDE, memoSource, sized } from "../../runtime/execution.js";
import { add, scale } from "../../runtime/elementwise.js";
import { layerNorm } from "../../kernels/layer-norm.js";
import { linear } from "../../kernels/linear.js";
import { pairHalf } from "./pairformer-block.js";
import { releaseGridAttentionWeights, uploadGridAttentionWeights } from "./grid-attention.js";
import { releaseTransitionWeights, uploadTransitionWeights } from "./transition.js";
import { releaseTriangleWeights, uploadTriangleWeights } from "./triangle.js";

const rnaSlotInputSourceUncached = (tokens, channels) => sized({ L: tokens, ELEMENTS: tokens * tokens * channels }, `${PRELUDE}${ONE_TARGET}
const int C4 = ${channels / 4};
uniform sampler2D pairTex;
uniform sampler2D sRowTex;
uniform sampler2D sColTex;
uniform sampler2D geomTex;
uniform sampler2D dgramWeightTex;
uniform sampler2D dRawWeightTex;

void main() {
  int texel = linearTexel();
  if (texel * 4 >= ELEMENTS) { result = vec4(0.0); return; }
  int group = texel % C4;
  int pair = texel / C4;
  int i = pair / L;
  int j = pair - i * L;

  vec4 total = fetch4(pairTex, texel)
    + fetch4(sRowTex, i * C4 + group)
    + fetch4(sColTex, j * C4 + group);
  int bin = int(fetch1(geomTex, pair * 2));
  float dist = fetch1(geomTex, pair * 2 + 1);
  if (bin > 0) total += fetch4(dgramWeightTex, (bin - 1) * C4 + group);
  total += dist * fetch4(dRawWeightTex, group);
  result = total;
}`);

export const rnaSlotInputSource = memoSource(rnaSlotInputSourceUncached);

export function uploadRnaTemplateWeights(execution, weights) {
  return {
    rnaTemplate: true,
    channels: weights.channels,
    targetFeatWidth: weights.targetFeatWidth,
    sRow: execution.uploadWeight(weights.sRow, "w.nucleo.rna-tpl.sRow"),
    sCol: execution.uploadWeight(weights.sCol, "w.nucleo.rna-tpl.sCol"),
    linearD: execution.uploadWeight(weights.linearD, "w.nucleo.rna-tpl.linearD"),
    linearDRaw: execution.uploadWeight(weights.linearDRaw, "w.nucleo.rna-tpl.linearDRaw"),
    outputLayerNormScale: execution.uploadWeight(weights.outputLayerNormScale, "w.nucleo.rna-tpl.lnScale"),
    outputLayerNormOffset: execution.uploadWeight(weights.outputLayerNormOffset, "w.nucleo.rna-tpl.lnOffset"),
    outputLinear: execution.uploadWeight(weights.outputLinear, "w.nucleo.rna-tpl.outLinear"),
    blocks: weights.blocks.map((block) => ({
      triangleMultiplicationOutgoing: uploadTriangleWeights(execution, block.triangleMultiplicationOutgoing),
      triangleMultiplicationIncoming: uploadTriangleWeights(execution, block.triangleMultiplicationIncoming),
      pairAttention1: uploadGridAttentionWeights(execution, block.pairAttention1),
      pairAttention2: uploadGridAttentionWeights(execution, block.pairAttention2),
      pairTransition: uploadTransitionWeights(execution, block.pairTransition),
    })),
  };
}

export function releaseRnaTemplateWeights(execution, weights) {
  for (const name of [
    "sRow", "sCol", "linearD", "linearDRaw",
    "outputLayerNormScale", "outputLayerNormOffset", "outputLinear",
  ]) {
    execution.release(weights[name]);
  }
  for (const block of weights.blocks) {
    releaseTriangleWeights(execution, block.triangleMultiplicationOutgoing);
    releaseTriangleWeights(execution, block.triangleMultiplicationIncoming);
    releaseGridAttentionWeights(execution, block.pairAttention1);
    releaseGridAttentionWeights(execution, block.pairAttention2);
    releaseTransitionWeights(execution, block.pairTransition);
  }
}

/**
 * Generator running Nucleo's RnaTemplateEmbedder over uploaded `slotGeoms` (`[pairs * 2]` each).
 * Returns the residual `z_template` tensor (caller owns and adds to `pair`).
 */
export function* rnaTemplateEmbeddingSteps(execution, call) {
  const {
    pair, targetFeat, pairMask, tokens, weights: w, slotGeoms,
    swapTransposedBias = false, divideByLength = false, epsilon = 1e-5,
  } = call;
  if (slotGeoms === undefined || slotGeoms.length === 0) return undefined;
  const C = w.channels;
  const pairs = tokens * tokens;

  const sRow = linear(execution, {
    x: targetFeat, weight: w.sRow, rows: tokens,
    inChannels: w.targetFeatWidth, outChannels: C, weightLayout: "in-major",
  });
  const sCol = linear(execution, {
    x: targetFeat, weight: w.sCol, rows: tokens,
    inChannels: w.targetFeatWidth, outChannels: C, weightLayout: "in-major",
  });

  let summed;
  for (let slot = 0; slot < slotGeoms.length; slot += 1) {
    let act = execution.allocate(pairs * C, `nucleo.rna-tpl.act.${slot}`);
    execution.dispatch({
      source: rnaSlotInputSource(tokens, C),
      output: act,
      inputs: {
        pairTex: pair, sRowTex: sRow, sColTex: sCol,
        geomTex: slotGeoms[slot], dgramWeightTex: w.linearD, dRawWeightTex: w.linearDRaw,
      },
      label: `nucleo.rna-tpl.input:${tokens}:${slot}`,
    });
    for (const block of w.blocks) {
      act = pairHalf(execution, {
        pair: act, pairMask, tokens, channels: C, weights: block,
        swapTransposedBias, divideByLength, epsilon,
      }, true);
    }
    const normed = layerNorm(execution, {
      x: act, weight: w.outputLayerNormScale, bias: w.outputLayerNormOffset,
      rows: pairs, channels: C, epsilon, variance: "fast",
    });
    execution.release(act);
    if (summed === undefined) {
      summed = normed;
    } else {
      const next = add(execution, summed, normed);
      execution.release(summed);
      execution.release(normed);
      summed = next;
    }
    yield { stage: "template", slot };
  }
  execution.release(sRow);
  execution.release(sCol);

  const averaged = slotGeoms.length === 1 ? summed : scale(execution, summed, 1 / slotGeoms.length);
  if (averaged !== summed) execution.release(summed);
  const out = linear(execution, {
    x: averaged, weight: w.outputLinear, rows: pairs,
    inChannels: C, outChannels: C, weightLayout: "in-major",
  });
  execution.release(averaged);
  out.label = "nucleo.rna-tpl.out";
  return out;
}
