/**
 * Nucleo's ContactMapModule on WebGL2 (Supplementary Algorithm 4).
 *
 * Reuses `pairformerBlock`, `layerNorm`, `linear`, and `uploadPairformerBlockWeights`.
 */
import { ONE_TARGET, PRELUDE, memoSource, sized } from "../../runtime/execution.js";
import { layerNorm } from "../../kernels/layer-norm.js";
import { linear } from "../../kernels/linear.js";
import {
  pairformerBlock, releasePairformerBlockWeights, uploadPairformerBlockWeights,
} from "./pairformer-block.js";

const contactAddTermsSourceUncached = (tokens, channels) => sized({ L: tokens, ELEMENTS: tokens * tokens * channels }, `${PRELUDE}${ONE_TARGET}
const int C4 = ${channels / 4};
uniform sampler2D zProjTex;
uniform sampler2D s1Tex;
uniform sampler2D s2Tex;
uniform sampler2D cmPairTex;
uniform sampler2D linContactTex;

void main() {
  int texel = linearTexel();
  if (texel * 4 >= ELEMENTS) { result = vec4(0.0); return; }
  int group = texel % C4;
  int pair = texel / C4;
  int i = pair / L;
  int j = pair - i * L;

  vec4 total = fetch4(zProjTex, texel)
    + fetch4(s1Tex, i * C4 + group)
    + fetch4(s2Tex, j * C4 + group);
  float cm = fetch1(cmPairTex, pair * 2);
  float m = fetch1(cmPairTex, pair * 2 + 1);
  if (cm > 0.0) total += fetch4(linContactTex, 0 * C4 + group);
  if (cm < 0.0) total += fetch4(linContactTex, 1 * C4 + group);
  if (cm == 0.0 && m > 0.0) total += fetch4(linContactTex, 2 * C4 + group);
  total += cm * fetch4(linContactTex, 3 * C4 + group);
  total += m * fetch4(linContactTex, 4 * C4 + group);
  result = total;
}`);

export const contactAddTermsSource = memoSource(contactAddTermsSourceUncached);

export function uploadContactMapWeights(execution, weights) {
  return {
    pairChannels: weights.pairChannels,
    singleChannels: weights.singleChannels,
    targetFeatWidth: weights.targetFeatWidth,
    linContact: execution.uploadWeight(weights.linContact, "w.nucleo.cm.linContact"),
    lnZInScale: execution.uploadWeight(weights.lnZInScale, "w.nucleo.cm.lnZInScale"),
    lnZInOffset: execution.uploadWeight(weights.lnZInOffset, "w.nucleo.cm.lnZInOffset"),
    linZIn: execution.uploadWeight(weights.linZIn, "w.nucleo.cm.linZIn"),
    linS1: execution.uploadWeight(weights.linS1, "w.nucleo.cm.linS1"),
    linS2: execution.uploadWeight(weights.linS2, "w.nucleo.cm.linS2"),
    lnSScale: execution.uploadWeight(weights.lnSScale, "w.nucleo.cm.lnSScale"),
    lnSOffset: execution.uploadWeight(weights.lnSOffset, "w.nucleo.cm.lnSOffset"),
    lnZOutScale: execution.uploadWeight(weights.lnZOutScale, "w.nucleo.cm.lnZOutScale"),
    lnZOutOffset: execution.uploadWeight(weights.lnZOutOffset, "w.nucleo.cm.lnZOutOffset"),
    finalZ: execution.uploadWeight(weights.finalZ, "w.nucleo.cm.finalZ"),
    lnSOutScale: execution.uploadWeight(weights.lnSOutScale, "w.nucleo.cm.lnSOutScale"),
    lnSOutOffset: execution.uploadWeight(weights.lnSOutOffset, "w.nucleo.cm.lnSOutOffset"),
    finalS: execution.uploadWeight(weights.finalS, "w.nucleo.cm.finalS"),
    blocks: weights.blocks.map((block) => uploadPairformerBlockWeights(execution, block)),
  };
}

export function releaseContactMapWeights(execution, weights) {
  for (const name of [
    "linContact", "lnZInScale", "lnZInOffset", "linZIn", "linS1", "linS2",
    "lnSScale", "lnSOffset", "lnZOutScale", "lnZOutOffset", "finalZ",
    "lnSOutScale", "lnSOutOffset", "finalS",
  ]) {
    execution.release(weights[name]);
  }
  for (const block of weights.blocks) releasePairformerBlockWeights(execution, block);
}

/**
 * Generator running ContactMapModule; returns `{ dz, ds }` (caller owns both and adds into `pair` and `single`).
 */
export function* contactMapSteps(execution, call) {
  const {
    pair, single, targetFeat, cmPair, pairMask, seqMask, tokens, weights: w,
    swapTransposedBias = false, divideByLength = false, epsilon = 1e-5,
  } = call;
  const C = w.pairChannels;
  const Cs = w.singleChannels;
  const pairs = tokens * tokens;

  const zNorm = layerNorm(execution, {
    x: pair, weight: w.lnZInScale, bias: w.lnZInOffset,
    rows: pairs, channels: C, epsilon, variance: "fast",
  });
  const zProj = linear(execution, {
    x: zNorm, weight: w.linZIn, rows: pairs,
    inChannels: C, outChannels: C, weightLayout: "in-major",
  });
  execution.release(zNorm);

  const s1 = linear(execution, {
    x: targetFeat, weight: w.linS1, rows: tokens,
    inChannels: w.targetFeatWidth, outChannels: C, weightLayout: "in-major",
  });
  const s2 = linear(execution, {
    x: targetFeat, weight: w.linS2, rows: tokens,
    inChannels: w.targetFeatWidth, outChannels: C, weightLayout: "in-major",
  });

  let curPair = execution.allocate(pairs * C, "nucleo.cm.zIn");
  execution.dispatch({
    source: contactAddTermsSource(tokens, C),
    output: curPair,
    inputs: {
      zProjTex: zProj, s1Tex: s1, s2Tex: s2, cmPairTex: cmPair, linContactTex: w.linContact,
    },
    label: `nucleo.cm.z-in:${tokens}`,
  });
  execution.release(zProj);
  execution.release(s1);
  execution.release(s2);

  let curSingle = layerNorm(execution, {
    x: single, weight: w.lnSScale, bias: w.lnSOffset,
    rows: tokens, channels: Cs, epsilon, variance: "fast",
  });

  for (let index = 0; index < w.blocks.length; index += 1) {
    const next = pairformerBlock(execution, {
      pair: curPair, single: curSingle, pairMask, seqMask, tokens, weights: w.blocks[index],
      swapTransposedBias, divideByLength, epsilon,
    });
    execution.release(curPair);
    execution.release(curSingle);
    curPair = next.pair;
    curSingle = next.single;
    yield { stage: "contact", index };
  }

  const zOutNorm = layerNorm(execution, {
    x: curPair, weight: w.lnZOutScale, bias: w.lnZOutOffset,
    rows: pairs, channels: C, epsilon, variance: "fast",
  });
  execution.release(curPair);
  const dz = linear(execution, {
    x: zOutNorm, weight: w.finalZ, rows: pairs,
    inChannels: C, outChannels: C, weightLayout: "in-major",
  });
  execution.release(zOutNorm);

  const sOutNorm = layerNorm(execution, {
    x: curSingle, weight: w.lnSOutScale, bias: w.lnSOutOffset,
    rows: tokens, channels: Cs, epsilon, variance: "fast",
  });
  execution.release(curSingle);
  const ds = linear(execution, {
    x: sOutNorm, weight: w.finalS, rows: tokens,
    inChannels: Cs, outChannels: Cs, weightLayout: "in-major",
  });
  execution.release(sOutNorm);
  return { dz, ds };
}
