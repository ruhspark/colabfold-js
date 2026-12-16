/**
 * Nucleo's RNA C1' 3D template featuriser (`nucleo/data/conditioning/template_cif.py` and
 * `nucleo/model/modules/rna_template.py` Supplementary Algorithm 3).
 *
 * Each template slot holds per-token coordinates (`coords`: Float32Array[tokens * 3]) and validity
 * (`mask`: Float32Array[tokens]). Polymer tokens take their residue's `C1'` coordinate; ligand tokens
 * take their matching atom coordinate.
 *
 * Distance binning uses Nucleo's exact strict open intervals (`nucleo/model/utils.py:194`):
 *   lower[b] = 3.25 + 1.25 * b,  upper[b] = 4.50 + 1.25 * b  (b = 0..38, 39 bins)
 *   dgram[b] = (dist > lower[b]) && (dist < upper[b])
 * Distances <= 3.25 A (including diagonal 0.0) and >= 52.0 A produce an all-zero one-hot vector.
 */
import { coordinateAtoms } from "../../heads/superpose-pdb.js";
import { parseCIFAtoms } from "../../input/mmcif-atoms.js";
import { chosenAltLocs } from "./template-input.js";

export const RNA_TEMPLATE_BIN_START = 3.25;
export const RNA_TEMPLATE_BIN_END = 52.0;
export const RNA_TEMPLATE_BIN_STEP = 1.25;
export const RNA_TEMPLATE_BINS = 39;
/** Upstream `nucleo/data/conditioning/slots.py:MAX_TEMPLATE_SLOTS` (`data.template.max_template_features`). */
export const MAX_RNA_TEMPLATE_SLOTS = 4;

function parseStructurePositions(text) {
  const c1Positions = new Map();
  const c1Exact = new Set();
  const atomPositions = new Map();
  const chainOrder = [];
  const seenChains = new Set();
  const noteChain = (chain) => {
    if (!seenChains.has(chain)) { seenChains.add(chain); chainOrder.push(chain); }
  };
  const recordC1 = (baseKey, name, pos) => {
    if (name === "C1'") {
      if (!c1Exact.has(baseKey)) { c1Exact.add(baseKey); c1Positions.set(baseKey, pos); }
    } else if (name === "C1*" && !c1Positions.has(baseKey)) {
      c1Positions.set(baseKey, pos);
    }
  };

  if (text.includes("_atom_site.")) {
    const raw = parseCIFAtoms(text);
    const keep = chosenAltLocs(raw.map((a) => ({
      key: `${a.chain}:${a.resSeq}${a.iCode}`, altLoc: a.altLoc, occupancy: a.occupancy,
    })));
    for (const a of raw) {
      if (!Number.isFinite(a.x) || !Number.isFinite(a.y) || !Number.isFinite(a.z)) continue;
      if (!Number.isFinite(a.resSeq)) continue;
      const resKey = `${a.chain}:${a.resSeq}${a.iCode}`;
      if (a.altLoc !== "" && keep.get(resKey) !== a.altLoc) continue;
      noteChain(a.chain);
      const pos = [a.x, a.y, a.z];
      const baseKey = `${a.chain}:${a.resSeq}`;
      recordC1(baseKey, a.name, pos);
      const atomKey = `${baseKey}:${a.name}`;
      if (!atomPositions.has(atomKey)) atomPositions.set(atomKey, pos);
    }
  } else {
    const atoms = coordinateAtoms(text);
    const keep = chosenAltLocs(atoms.points.map((_, i) => ({
      key: `${atoms.chains[i]}:${atoms.residues[i]}`, altLoc: atoms.altLocs[i], occupancy: atoms.occupancies[i],
    })));
    for (let i = 0; i < atoms.points.length; i += 1) {
      const chain = atoms.chains[i];
      const resKey = `${chain}:${atoms.residues[i]}`;
      if (atoms.altLocs[i] !== "" && keep.get(resKey) !== atoms.altLocs[i]) continue;
      const resSeq = parseInt(atoms.residues[i], 10);
      if (!Number.isFinite(resSeq)) continue;
      noteChain(chain);
      const baseKey = `${chain}:${resSeq}`;
      recordC1(baseKey, atoms.names[i], atoms.points[i]);
      const atomKey = `${baseKey}:${atoms.names[i]}`;
      if (!atomPositions.has(atomKey)) atomPositions.set(atomKey, atoms.points[i]);
    }
  }
  return { c1Positions, atomPositions, chainOrder };
}

function tokenAtomName(batch, token) {
  const dense = batch.refMask.length / batch.asymId.length;
  for (let slot = 0; slot < dense; slot += 1) {
    const flat = token * dense + slot;
    if (batch.refMask[flat] === 0) continue;
    let name = "";
    for (let c = 0; c < 4; c += 1) {
      const v = batch.refAtomNameChars[flat * 4 + c];
      if (v > 0 && v < 64) name += String.fromCharCode(v + 32);
    }
    return name.trim();
  }
  return "";
}

function resolveChainKey(key) {
  if (typeof key === "number") return key;
  if (/^\d+$/.test(key)) return Number(key);
  if (/^chain_\d+$/.test(key)) return Number(key.slice(6));
  if (key.length === 1 && key >= "A" && key <= "Z") return key.charCodeAt(0) - 65;
  throw new Error(`rnaTemplateSlotFromStructure: invalid chain key ${JSON.stringify(key)}`);
}

function lookupPerChain(spec, asym, defaultValue) {
  if (spec === undefined || spec === null) return defaultValue;
  if (typeof spec === "number" || Array.isArray(spec) || spec instanceof Map) return spec;
  if (typeof spec === "object") {
    if (spec[asym] !== undefined) return spec[asym];
    const letter = asym < 26 ? String.fromCharCode(65 + asym) : undefined;
    if (letter !== undefined && spec[letter] !== undefined) return spec[letter];
    if (spec[`chain_${asym}`] !== undefined) return spec[`chain_${asym}`];
  }
  return defaultValue;
}

function resolveResidueMap(spec, asym) {
  if (spec === undefined || spec === null) return null;
  if (spec instanceof Map) return spec;
  if (typeof spec !== "object" || Array.isArray(spec)) {
    throw new Error("rnaTemplateSlotFromStructure: residueMap must be a Map or plain object");
  }
  const values = Object.values(spec);
  if (values.length === 0) return null;
  // Flat `{ [queryRes]: fileRes }` (scalar values) applies to every mapped chain, matching `Map`;
  // per-chain `{ A: { ... }, B: Map }` (object/Map values) dispatches by chain key.
  const isPerChain = values.some((v) => v !== null && typeof v === "object");
  if (!isPerChain) return spec;
  if (spec[asym] !== undefined) return spec[asym];
  const letter = asym < 26 ? String.fromCharCode(65 + asym) : undefined;
  if (letter !== undefined && spec[letter] !== undefined) return spec[letter];
  if (spec[`chain_${asym}`] !== undefined) return spec[`chain_${asym}`];
  return null;
}

function isNonEmptyResidueMap(spec) {
  if (spec === undefined || spec === null) return false;
  if (spec instanceof Map) return spec.size > 0;
  if (typeof spec !== "object" || Array.isArray(spec)) return true;
  const values = Object.values(spec);
  if (values.length === 0) return false;
  const isPerChain = values.some((v) => v !== null && typeof v === "object");
  if (!isPerChain) return true;
  return values.some((m) => (m instanceof Map ? m.size > 0 : (m !== null && typeof m === "object" && Object.keys(m).length > 0)));
}

/**
 * Extract one Nucleo RNA template slot `{ coords, mask, covered }` from a PDB or mmCIF structure.
 *
 * @param {string} text PDB or mmCIF file contents
 * @param {object} batch featuriseProtein's batch
 * @param {{
 *   chain?: string,
 *   queryChain?: number,
 *   chainMap?: Record<string|number, string>,
 *   residueOffset?: number | Record<string|number, number>,
 *   residueMap?: Map<number, number> | Record<number, number> | Record<string|number, Map<number, number> | Record<number, number>>,
 *   ranges?: Array<[number, number]> | Record<string|number, Array<[number, number]>>,
 *   allowEmpty?: boolean,
 * }} [options]
 * @returns {{coords: Float32Array, mask: Float32Array, covered: number}}
 */
export function rnaTemplateSlotFromStructure(text, batch, options = {}) {
  const tokens = batch.asymId.length;
  const nPolymer = (batch.chains ?? batch.chainLengths).length;
  const { c1Positions, atomPositions, chainOrder } = parseStructurePositions(text);

  // Build query asym -> file chain mapping.
  const chainMap = new Map();
  if (options.chainMap !== undefined) {
    for (const [k, fileChain] of Object.entries(options.chainMap)) {
      chainMap.set(resolveChainKey(k), fileChain);
    }
  } else if (options.chain !== undefined) {
    chainMap.set(options.queryChain ?? 0, options.chain);
  } else if (options.queryChain !== undefined) {
    const fallback = chainOrder[0];
    if (fallback !== undefined) chainMap.set(options.queryChain, fallback);
  } else {
    for (let asym = 0; asym < nPolymer; asym += 1) {
      const letter = asym < 26 ? String.fromCharCode(65 + asym) : undefined;
      if (letter !== undefined && chainOrder.includes(letter)) chainMap.set(asym, letter);
      else if (chainOrder[asym] !== undefined) chainMap.set(asym, chainOrder[asym]);
    }
  }

  const coords = new Float32Array(tokens * 3);
  const mask = new Float32Array(tokens);
  const expectResMapMatch = isNonEmptyResidueMap(options.residueMap);
  let residueMapMatches = 0;
  let covered = 0;

  for (let t = 0; t < tokens; t += 1) {
    const asym = batch.asymId[t] - 1;
    const fileChain = chainMap.get(asym);
    if (fileChain === undefined) continue;
    const resId = batch.residueIndex[t];
    const ranges = lookupPerChain(options.ranges, asym, null);
    if (ranges !== null && !ranges.some(([lo, hi]) => resId >= lo && resId <= hi)) continue;

    const rawResMap = resolveResidueMap(options.residueMap, asym);
    let fileRes;
    if (rawResMap instanceof Map) fileRes = rawResMap.get(resId);
    else if (rawResMap !== null && typeof rawResMap === "object") fileRes = rawResMap[resId];
    else fileRes = resId - lookupPerChain(options.residueOffset, asym, 0);
    if (fileRes === undefined || fileRes === null) continue;

    const pos = asym < nPolymer
      ? c1Positions.get(`${fileChain}:${fileRes}`)
      : atomPositions.get(`${fileChain}:${fileRes}:${tokenAtomName(batch, t)}`);
    if (pos !== undefined) {
      coords[t * 3] = pos[0];
      coords[t * 3 + 1] = pos[1];
      coords[t * 3 + 2] = pos[2];
      mask[t] = 1;
      covered += 1;
      if (rawResMap !== null) residueMapMatches += 1;
    }
  }

  if (expectResMapMatch && residueMapMatches === 0) {
    throw new Error("RNA template residueMap matched 0 tokens; check chain keys and residue numbering");
  }
  if (covered === 0 && options.allowEmpty !== true) {
    throw new Error("RNA template structure mapped 0 tokens; check chain/chainMap, residueOffset, or C1' atoms");
  }
  return { coords, mask, covered };
}

/**
 * Validate and return filled `{ coords, mask }` RNA template slots.
 *
 * Matches upstream `nucleo/data/conditioning/slots.py` (`compacted()` / `n_filled` / `MAX_TEMPLATE_SLOTS = 4`):
 * empty all-masked slots are dropped rather than diluting the slot mean, non-finite mask/coords throw loudly,
 * and more than `MAX_RNA_TEMPLATE_SLOTS` filled slots are refused.
 */
export function normalizeRnaTemplateSlots(slots, tokens) {
  if (slots === undefined || slots === null || slots.length === 0) return [];
  const out = [];
  for (let idx = 0; idx < slots.length; idx += 1) {
    const slot = slots[idx];
    if (slot === undefined || slot === null) continue;
    if (slot.coords === undefined || slot.mask === undefined) {
      throw new Error(`RNA template slot ${idx} must carry { coords, mask } (build with rnaTemplateSlotFromStructure)`);
    }
    if (slot.coords.length !== tokens * 3) {
      throw new Error(`RNA template slot ${idx} coords length ${slot.coords.length} !== ${tokens * 3}`);
    }
    if (slot.mask.length !== tokens) {
      throw new Error(`RNA template slot ${idx} mask length ${slot.mask.length} !== ${tokens}`);
    }
    let filled = false;
    for (let t = 0; t < tokens; t += 1) {
      const m = slot.mask[t];
      if (!Number.isFinite(m)) {
        throw new Error(`RNA template slot ${idx} mask[${t}] is non-finite`);
      }
      if (m > 0) {
        filled = true;
        if (!Number.isFinite(slot.coords[t * 3])
            || !Number.isFinite(slot.coords[t * 3 + 1])
            || !Number.isFinite(slot.coords[t * 3 + 2])) {
          throw new Error(`RNA template slot ${idx} coords for token ${t} contain a non-finite value`);
        }
      }
    }
    if (filled) out.push(slot);
  }
  if (out.length > MAX_RNA_TEMPLATE_SLOTS) {
    throw new Error(`Nucleo supports at most ${MAX_RNA_TEMPLATE_SLOTS} RNA template slots (got ${out.length})`);
  }
  return out;
}

/**
 * Pack one RNA template slot's pairwise C1' geometry as `[tokens * tokens * 2]` float32:
 *   `[binPlusOne, distMasked]` per pair `(i, j)`.
 *
 * `binPlusOne` is `1..39` when `distMasked` falls strictly inside `(lower[b], upper[b])` and `0` otherwise
 * (exact match to `nucleo/model/utils.py:194`: `(x > lower_bins) * (x < upper_bins)`).
 */
export function packRnaTemplateSlot(slot, tokens) {
  const { coords, mask } = slot;
  const packed = new Float32Array(tokens * tokens * 2);
  const lower = new Float32Array(RNA_TEMPLATE_BINS);
  const upper = new Float32Array(RNA_TEMPLATE_BINS);
  for (let b = 0; b < RNA_TEMPLATE_BINS; b += 1) {
    lower[b] = Math.fround(RNA_TEMPLATE_BIN_START + RNA_TEMPLATE_BIN_STEP * b);
    upper[b] = Math.fround(lower[b] + RNA_TEMPLATE_BIN_STEP);
  }
  for (let i = 0; i < tokens; i += 1) {
    const mi = mask[i] > 0 ? 1 : 0;
    if (mi === 0) continue;
    const xi = coords[i * 3];
    const yi = coords[i * 3 + 1];
    const zi = coords[i * 3 + 2];
    for (let j = 0; j < tokens; j += 1) {
      if (!(mask[j] > 0)) continue;
      const p = (i * tokens + j) * 2;
      if (i === j) {
        packed[p] = 0;
        packed[p + 1] = 0;
        continue;
      }
      const dx = Math.fround(xi - coords[j * 3]);
      const dy = Math.fround(yi - coords[j * 3 + 1]);
      const dz = Math.fround(zi - coords[j * 3 + 2]);
      const dist = Math.fround(Math.sqrt(Math.fround(dx * dx + dy * dy + dz * dz)));
      packed[p + 1] = dist;
      let binPlusOne = 0;
      if (dist > lower[0] && dist < upper[RNA_TEMPLATE_BINS - 1]) {
        const guess = Math.floor((dist - RNA_TEMPLATE_BIN_START) / RNA_TEMPLATE_BIN_STEP);
        for (let b = Math.max(0, guess - 1); b <= Math.min(RNA_TEMPLATE_BINS - 1, guess + 1); b += 1) {
          if (dist > lower[b] && dist < upper[b]) { binPlusOne = b + 1; break; }
        }
      }
      packed[p] = binPlusOne;
    }
  }
  return packed;
}
