/**
 * Nucleo's ContactMapModule (Supplementary Algorithm 4):
 *   feats[i, j] = [cm > 0, cm < 0, (cm == 0) * mask, cm, mask]
 *   z_in = lin_z_in(ln_z_in(z)) + lin_s1(targetFeat)[i] + lin_s2(targetFeat)[j] + lin_contact(feats)
 *   s_in = ln_s(s)
 *   s_out, z_out = pairformer_stack_4x(s_in, z_in)
 *   return { dz: final_z(ln_z_out(z_out)), ds: final_s(ln_s_out(s_out)) }
 *
 * Returns null when no contact pairs are known (`hasContactMap(input)` is false).
 */
import { layerNorm, linear, pairformerBlock } from "./pairformer.js";
import { hasContactMap } from "../../../shared/af3/featurise/constraints.js";

export function contactMapModule(input, weights, dialect) {
  if (!hasContactMap(input)) return null;
  const { tokens, pair, single, targetFeat, contactMap, contactMapMask, pairMask, seqMask } = input;
  const pairs = tokens * tokens;
  const C = weights.pairChannels;
  const Cs = weights.singleChannels;

  if (contactMap.length !== pairs || contactMapMask.length !== pairs) {
    throw new Error(`contactMap/contactMapMask have ${contactMap.length}/${contactMapMask.length} entries; expected ${pairs}`);
  }

  const feats = new Float32Array(pairs * 5);
  for (let p = 0; p < pairs; p += 1) {
    const m = contactMapMask[p] > 0 ? 1 : 0;
    const cm = m > 0 ? contactMap[p] : 0;
    const base = p * 5;
    feats[base] = cm > 0 ? 1 : 0;
    feats[base + 1] = cm < 0 ? 1 : 0;
    feats[base + 2] = cm === 0 && m > 0 ? 1 : 0;
    feats[base + 3] = cm;
    feats[base + 4] = m;
  }

  const zProj = linear(
    layerNorm(pair, pairs, C, weights.lnZInScale, weights.lnZInOffset),
    pairs, C, C, weights.linZIn);
  const cProj = linear(feats, pairs, 5, C, weights.linContact);
  const s1 = linear(targetFeat, tokens, weights.targetFeatWidth, C, weights.linS1);
  const s2 = linear(targetFeat, tokens, weights.targetFeatWidth, C, weights.linS2);

  const zIn = new Float32Array(pairs * C);
  for (let i = 0; i < tokens; i += 1) {
    const rOff = i * C;
    for (let j = 0; j < tokens; j += 1) {
      const cOff = j * C;
      const base = (i * tokens + j) * C;
      for (let c = 0; c < C; c += 1) {
        zIn[base + c] = zProj[base + c] + s1[rOff + c] + s2[cOff + c] + cProj[base + c];
      }
    }
  }
  const sIn = layerNorm(single, tokens, Cs, weights.lnSScale, weights.lnSOffset);

  let state = { pair: zIn, single: sIn, pairMask, seqMask, tokens };
  for (let index = 0; index < weights.blocks.length; index += 1) {
    const next = pairformerBlock(state, weights.blocks[index], dialect);
    state = { ...state, pair: next.pair, single: next.single };
  }

  const dz = linear(
    layerNorm(state.pair, pairs, C, weights.lnZOutScale, weights.lnZOutOffset),
    pairs, C, C, weights.finalZ);
  const ds = linear(
    layerNorm(state.single, tokens, Cs, weights.lnSOutScale, weights.lnSOutOffset),
    tokens, Cs, Cs, weights.finalS);
  return { dz, ds };
}
