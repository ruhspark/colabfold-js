/**
 * Pocket and contact constraints as the two families trained on them read them: boltz2's contact conditioning and
 * chai-1's two distance restraints. af3-any-model's `constraints` input (docs/input.md there, model_features.py
 * _boltz2_constraints and _chai1_constraints), built on the FINISHED batch - after every featurisation rewrite - from
 * each token's chain, residue and atom names, as af3-any-model's `_constraint_tokens` reads its token-atom layout.
 *
 * A constraint here is RESOLVED: its chains are asym numbers in the featuriser's order (polymer chains first, then
 * each ligand, from 0 - the numbering `bondedAtomPairs` already reaches featuriseProtein in), not the job's letters.
 *
 *   { kind: "pocket", binder: <asym>, contacts: [{asym, residue, atom?}, ...], maxDistance }
 *   { kind: "contact", token1: {asym, residue, atom?}, token2: {...}, maxDistance }
 *
 * 🔴 NOTHING IS DROPPED. chai-lab logs a restraint it cannot place and then drops EVERY restraint of the job; boltz
 * raises. Both raise here, as af3-any-model does, with the constraint's index.
 */

/** boltz's contact classes (featurizerv2.py), the one-hot's order. */
export const CONTACT_CLASSES = Object.freeze({
  UNSPECIFIED: 0, UNSELECTED: 1, "POCKET>BINDER": 2, "BINDER>POCKET": 3, CONTACT: 4,
});

/** Which families read constraints, and as what. */
export const CONSTRAINT_FAMILIES = Object.freeze({ boltz2: "boltz2", chai1: "chai1", nucleo: "nucleo" });

const DBN_OPEN = { "(": ")", "[": "]", "{": "}", "<": ">" };
const DBN_CLOSE = { ")": "(", "]": "[", "}": "{", ">": "<" };
const DBN_UNPAIRED = new Set([".", "-", ",", "_"]);

function isAsciiUpper(ch) {
  const c = ch.charCodeAt(0);
  return c >= 65 && c <= 90;
}

function isAsciiLower(ch) {
  const c = ch.charCodeAt(0);
  return c >= 97 && c <= 122;
}

/**
 * Normalise a caller-supplied `secondaryStructure` option: strip whitespace and treat empty / whitespace-only
 * values (string, array, or chain map) as absent (`undefined`). Invalid types pass through to `parseDotBracket`.
 */
export function normalizeSecondaryStructure(value) {
  if (value === undefined || value === null) return undefined;
  if (typeof value === "string") {
    const stripped = value.replace(/\s+/g, "");
    return stripped.length === 0 ? undefined : stripped;
  }
  if (Array.isArray(value)) {
    const cleaned = value.map((v) => (typeof v === "string" ? v.replace(/\s+/g, "") : v));
    const hasAny = cleaned.some((v) => v !== null && v !== undefined && v !== "");
    return hasAny ? cleaned : undefined;
  }
  if (typeof value === "object") {
    const cleaned = {};
    let hasAny = false;
    for (const [k, v] of Object.entries(value)) {
      const next = typeof v === "string" ? v.replace(/\s+/g, "") : v;
      if (next !== null && next !== undefined && next !== "") {
        cleaned[k] = next;
        hasAny = true;
      }
    }
    return hasAny ? cleaned : undefined;
  }
  return value;
}

/**
 * Parse dot-bracket secondary structure (standard `()`, pseudoknot `[] {} <>` and letter pairs `A/a`, `B/b`, ...,
 * unpaired `. - , _`, and multi-chain `:`/`&` separators) into 0-based residue pairs.
 *
 * Mirrors `nucleo/data/conditioning/contacts.py:pairs_from_dot_bracket`, extending single-string multi-chain
 * inputs with unambiguous `:`/`&` chain separators (`:` is never treated as an unpaired symbol).
 *
 * @param {string | (string|null|undefined)[] | Record<string, string>} dotBracket
 * @param {number[]} [expectedLengths] residue count per polymer chain
 * @returns {Array<[{chain: number, index: number}, {chain: number, index: number}]>}
 */
export function parseDotBracket(dotBracket, expectedLengths = undefined) {
  /** @type {Array<{chain: number, text: string}>} */
  const segments = [];
  if (typeof dotBracket === "string") {
    const cleaned = dotBracket.replace(/\s+/g, "");
    const hasSep = cleaned.includes("&") || cleaned.includes(":");
    if (expectedLengths !== undefined && expectedLengths.length > 1) {
      const total = expectedLengths.reduce((a, b) => a + b, 0);
      if (hasSep) {
        const parts = cleaned.split(/[&:]/);
        if (parts.length !== expectedLengths.length) {
          throw new Error(`secondaryStructure has ${parts.length} chain segment(s) for ${expectedLengths.length} polymer chains`);
        }
        parts.forEach((text, chain) => segments.push({ chain, text }));
      } else if (cleaned.length === total) {
        let offset = 0;
        expectedLengths.forEach((len, chain) => {
          segments.push({ chain, text: cleaned.slice(offset, offset + len) });
          offset += len;
        });
      } else {
        throw new Error(`secondaryStructure has ${cleaned.length} characters for ${total} residues across ${expectedLengths.length} chains`);
      }
    } else {
      segments.push({ chain: 0, text: cleaned });
    }
  } else if (Array.isArray(dotBracket)) {
    if (expectedLengths !== undefined && dotBracket.length > expectedLengths.length) {
      throw new Error(`secondaryStructure has ${dotBracket.length} entries for ${expectedLengths.length} polymer chains`);
    }
    dotBracket.forEach((text, chain) => {
      if (text !== null && text !== undefined && text !== "") {
        segments.push({ chain, text: typeof text === "string" ? text.replace(/\s+/g, "") : text });
      }
    });
  } else if (dotBracket !== null && typeof dotBracket === "object") {
    for (const [key, text] of Object.entries(dotBracket)) {
      let chain;
      if (/^\d+$/.test(key)) chain = Number(key);
      else if (/^chain_\d+$/.test(key)) chain = Number(key.slice(6));
      else if (key.length === 1 && isAsciiUpper(key)) chain = key.charCodeAt(0) - 65;
      else throw new Error(`secondaryStructure: invalid chain key ${JSON.stringify(key)}`);
      if (expectedLengths !== undefined && (chain < 0 || chain >= expectedLengths.length)) {
        throw new Error(`secondaryStructure: chain ${JSON.stringify(key)} out of range for ${expectedLengths.length} polymer chains`);
      }
      if (text !== null && text !== undefined && text !== "") {
        segments.push({ chain, text: typeof text === "string" ? text.replace(/\s+/g, "") : text });
      }
    }
  } else {
    throw new Error("secondaryStructure must be a dot-bracket string, array of strings, or chain map");
  }

  for (const { chain, text } of segments) {
    if (typeof text !== "string") {
      throw new Error(`secondaryStructure chain ${chain}: expected dot-bracket string`);
    }
    if (expectedLengths !== undefined && text.length !== expectedLengths[chain]) {
      throw new Error(`secondaryStructure chain ${chain}: ${text.length} characters for ${expectedLengths[chain]} residues`);
    }
  }

  /** @type {Map<string, Array<{chain: number, index: number}>>} */
  const stacks = new Map();
  const pairs = [];
  for (const { chain, text } of segments) {
    for (let k = 0; k < text.length; k += 1) {
      const ch = text[k];
      if (DBN_OPEN[ch] !== undefined || isAsciiUpper(ch)) {
        let stack = stacks.get(ch);
        if (stack === undefined) { stack = []; stacks.set(ch, stack); }
        stack.push({ chain, index: k });
      } else if (DBN_CLOSE[ch] !== undefined || isAsciiLower(ch)) {
        const opener = isAsciiLower(ch) ? ch.toUpperCase() : DBN_CLOSE[ch];
        const stack = stacks.get(opener);
        if (stack === undefined || stack.length === 0) {
          throw new Error(`secondaryStructure chain ${chain}: unbalanced ${JSON.stringify(ch)} at position ${k + 1}`);
        }
        const left = stack.pop();
        pairs.push([left, { chain, index: k }]);
      } else if (!DBN_UNPAIRED.has(ch)) {
        throw new Error(`secondaryStructure chain ${chain}: unknown character ${JSON.stringify(ch)} at position ${k + 1}`);
      }
    }
  }
  for (const [opener, stack] of stacks) {
    if (stack.length > 0) {
      const at = stack[stack.length - 1];
      throw new Error(`secondaryStructure chain ${at.chain}: unclosed ${JSON.stringify(opener)} at position ${at.index + 1}`);
    }
  }
  return pairs;
}

/** True when input carries a Nucleo contact map with at least one known pair (`ContactMapModule.has_input`). */
export function hasContactMap(input) {
  const cm = input?.contactMap;
  const mask = input?.contactMapMask;
  if (cm === undefined || cm === null || mask === undefined || mask === null) return false;
  for (let i = 0; i < mask.length; i += 1) {
    if (mask[i] > 0) return true;
  }
  return false;
}

/** Pack `(contactMap, contactMapMask)` into `[pairs, 2]` float32 (`[cm * mask, mask]`) for GPU shaders. */
export function packContactMapPairs(contactMap, contactMapMask, tokens) {
  const pairs = tokens * tokens;
  if (contactMap.length !== pairs || contactMapMask.length !== pairs) {
    throw new Error(`contactMap/contactMapMask have ${contactMap.length}/${contactMapMask.length} entries; expected ${pairs}`);
  }
  const packed = new Float32Array(pairs * 2);
  for (let p = 0; p < pairs; p += 1) {
    const rawMask = contactMapMask[p];
    if (!Number.isFinite(rawMask)) {
      throw new Error(`contactMapMask contains non-finite value at pair ${p}`);
    }
    const m = rawMask > 0 ? 1 : 0;
    if (m > 0) {
      const v = contactMap[p];
      if (!Number.isFinite(v)) {
        throw new Error(`contactMap contains non-finite value at pair ${p}`);
      }
      packed[p * 2] = v;
    } else {
      packed[p * 2] = 0;
    }
    packed[p * 2 + 1] = m;
  }
  return packed;
}

const PROTEIN_LETTERS = "ARNDCQEGHILKMFPSTWYVX";

/** Per token: [asym (0-based), residue, Set of atom names]; asym -1 for padding. */
function constraintTokens(batch) {
  const tokens = batch.asymId.length;
  const dense = batch.refMask.length / tokens;
  const out = [];
  for (let t = 0; t < tokens; t += 1) {
    const names = new Set();
    for (let slot = 0; slot < dense; slot += 1) {
      const flat = t * dense + slot;
      if (batch.refMask[flat] === 0) continue;
      let name = "";
      for (let c = 0; c < 4; c += 1) {
        const v = batch.refAtomNameChars[flat * 4 + c];
        if (v > 0 && v < 64) name += String.fromCharCode(v + 32);
      }
      names.add(name.trim());
    }
    out.push([names.size === 0 ? -1 : batch.asymId[t] - 1, batch.residueIndex[t], names]);
  }
  return out;
}

const polymerChains = (batch) => (batch.chains ?? batch.chainLengths).length;
const describe = (end) => `[${end.asym}, ${end.residue}${end.atom === undefined ? "" : `, ${end.atom}`}]`;

/** boltz's token_spec_to_ids: a polymer residue is every token of it, a ligand atom its one token. */
function boltzTokens(tokens, batch, end, where) {
  const ligand = end.asym >= polymerChains(batch);
  const hasAtom = end.atom !== undefined && end.atom !== null && end.atom !== "";
  if (ligand && !hasAtom) throw new Error(`${where} ${describe(end)}: a ligand token is named by its atom`);
  if (!ligand && hasAtom) {
    throw new Error(`${where} ${describe(end)}: boltz2 conditions polymer residues, not atoms`);
  }
  const hit = [];
  tokens.forEach(([asym, residue, names], t) => {
    if (asym === end.asym && residue === end.residue && (!ligand || names.has(end.atom))) hit.push(t);
  });
  if (hit.length === 0) throw new Error(`${where} ${describe(end)} names no token of the input`);
  return hit;
}

function checkCommon(constraint, where) {
  const d = constraint.maxDistance;
  if (typeof d !== "number" || !(d > 0)) {
    throw new Error(`${where}: maxDistance must be a positive number of Angstrom`);
  }
  if (constraint.force === true) {
    throw new Error(`${where}: force (steering the sampler toward the constraint) is not implemented;`
      + " drop it to condition the network only");
  }
}

/**
 * boltz-2's contact_conditioning and contact_threshold (featurizerv2.py process_token_features, inference branch):
 * every pair UNSELECTED; a pocket marks [binder, pocket] BINDER>POCKET and [pocket, binder] POCKET>BINDER at its
 * distance, for every token of each pocket residue; then a contact marks CONTACT both ways between the FIRST token
 * each end names. Later writes win. All UNSELECTED becomes all UNSPECIFIED.
 */
function boltz2Features(batch, constraints) {
  const tokens = constraintTokens(batch);
  const n = tokens.length;
  const classes = new Int32Array(n * n).fill(CONTACT_CLASSES.UNSELECTED);
  const threshold = new Float32Array(n * n);
  const set = (i, j, cls, d) => { classes[i * n + j] = cls; threshold[i * n + j] = d; };
  const pockets = constraints.map((c, k) => [k, c]).filter(([, c]) => c.kind === "pocket");
  const contacts = constraints.map((c, k) => [k, c]).filter(([, c]) => c.kind === "contact");
  for (const [k, c] of pockets) {
    const binder = [];
    tokens.forEach(([asym], t) => { if (asym === c.binder) binder.push(t); });
    if (binder.length === 0) throw new Error(`constraints[${k}] pocket: binder chain ${c.binder} has no token`);
    for (const end of c.contacts) {
      for (const t of boltzTokens(tokens, batch, end, `constraints[${k}] pocket`)) {
        for (const b of binder) {
          set(b, t, CONTACT_CLASSES["BINDER>POCKET"], c.maxDistance);
          set(t, b, CONTACT_CLASSES["POCKET>BINDER"], c.maxDistance);
        }
      }
    }
  }
  for (const [k, c] of contacts) {
    const i = boltzTokens(tokens, batch, c.token1, `constraints[${k}] token1`)[0];
    const j = boltzTokens(tokens, batch, c.token2, `constraints[${k}] token2`)[0];
    set(i, j, CONTACT_CLASSES.CONTACT, c.maxDistance);
    set(j, i, CONTACT_CLASSES.CONTACT, c.maxDistance);
  }
  if (classes.every((cls) => cls === CONTACT_CLASSES.UNSELECTED)) classes.fill(CONTACT_CLASSES.UNSPECIFIED);
  return { contactConditioning: classes, contactThreshold: threshold };
}

/**
 * chai-1's TokenDistanceRestraint and TokenPairPocketRestraint (generators/token_dist_restraint.py,
 * token_pair_pocket_restraint.py): distances, -1 where none. A contact sets [token1, token2] only - NOT symmetric -,
 * a pocket [pocket residue, every token of the binder chain]. Each end a standard protein residue of exactly one
 * token; a ligand only as a pocket's binder.
 */
function chai1Features(batch, constraints) {
  const tokens = constraintTokens(batch);
  const n = tokens.length;
  const kinds = batch.chainKinds ?? [];
  const sequences = batch.chains ?? [];
  const residue = (end, where) => {
    if (end.atom !== undefined && end.atom !== null && end.atom !== "") {
      throw new Error(`${where} ${describe(end)}: chai1 conditions residues, not atoms`);
    }
    if (end.asym >= polymerChains(batch) || (kinds[end.asym] ?? "protein") !== "protein") {
      throw new Error(`${where} ${describe(end)}: chai1 restrains protein residues only (a ligand only as a binder)`);
    }
    const letter = (sequences[end.asym] ?? "")[end.residue - 1];
    if (letter === undefined || !PROTEIN_LETTERS.includes(letter)) {
      throw new Error(`${where} ${describe(end)}: chai1 restrains standard residues only`);
    }
    const hit = [];
    tokens.forEach(([asym, res], t) => { if (asym === end.asym && res === end.residue) hit.push(t); });
    if (hit.length !== 1) {
      throw new Error(`${where} ${describe(end)}: chai1 wants a residue of exactly one token, found ${hit.length}`);
    }
    return hit[0];
  };
  const contact = new Float32Array(n * n).fill(-1);
  const pocket = new Float32Array(n * n).fill(-1);
  constraints.forEach((c, k) => {
    if (c.kind === "contact") {
      const i = residue(c.token1, `constraints[${k}] token1`);
      const j = residue(c.token2, `constraints[${k}] token2`);
      contact[i * n + j] = c.maxDistance;
    } else {
      const binder = [];
      tokens.forEach(([asym], t) => { if (asym === c.binder) binder.push(t); });
      if (binder.length === 0) throw new Error(`constraints[${k}] pocket: binder chain ${c.binder} has no token`);
      for (const end of c.contacts) {
        const t = residue(end, `constraints[${k}] pocket`);
        for (const b of binder) pocket[t * n + b] = c.maxDistance;
      }
    }
  });
  return { tokenDistanceRestraint: contact, tokenPairPocketRestraint: pocket };
}

/**
 * Nucleo's ContactMapModule features (`nucleo/data/conditioning/contacts.py`):
 * symmetric `contactMap` [N*N] float32 (>0 in contact, <0 far apart, 0 known in-between)
 * and `contactMapMask` [N*N] float32 (1 where known, 0 where unknown).
 */
function nucleoFeatures(batch, constraints) {
  const tokens = constraintTokens(batch);
  const n = tokens.length;
  const contactMap = new Float32Array(n * n);
  const contactMapMask = new Float32Array(n * n);

  // Per polymer chain: ordered unique residue indices -> last token of each residue (`contacts.py:53`).
  const nPolymer = polymerChains(batch);
  const chainResTokens = Array.from({ length: nPolymer }, () => new Map());
  tokens.forEach(([asym, residue], t) => {
    if (asym >= 0 && asym < nPolymer) chainResTokens[asym].set(residue, t);
  });
  const chainOrderedTokens = chainResTokens.map((resMap) =>
    [...resMap.entries()].sort(([a], [b]) => a - b).map(([, t]) => t));
  const chainLengths = chainOrderedTokens.map((arr) => arr.length);

  const resolveEnd = (end, where) => {
    if (!Number.isInteger(end?.asym) || end.asym < 0) {
      throw new Error(`${where} ${describe(end)}: asym must be a non-negative integer`);
    }
    const hasAtom = end.atom !== undefined && end.atom !== null && end.atom !== "";
    let picked = -1;
    tokens.forEach(([asym, residue, names], t) => {
      if (asym === end.asym && residue === end.residue && (!hasAtom || names.has(end.atom))) {
        picked = t;
      }
    });
    if (picked < 0) throw new Error(`${where} ${describe(end)} names no token of the input`);
    return picked;
  };

  let anyKnown = false;
  constraints.forEach((c, k) => {
    const where = `constraints[${k}]`;
    if (c.force === true) {
      throw new Error(`${where}: force (steering the sampler toward the constraint) is not implemented;`
        + " drop it to condition the network only");
    }
    if (c.kind === "secondaryStructure") {
      const weight = c.weight ?? 1.0;
      if (typeof weight !== "number" || !Number.isFinite(weight)) {
        throw new Error(`${where}: weight must be a finite number`);
      }
      if (c.asym !== undefined && (!Number.isInteger(c.asym) || c.asym < 0 || c.asym >= nPolymer)) {
        throw new Error(`${where}: asym ${c.asym} must be an integer in [0, ${nPolymer - 1}]`);
      }
      const targetChains = c.asym !== undefined ? [chainLengths[c.asym]] : chainLengths;
      const pairs = parseDotBracket(c.dotBracket, targetChains);
      for (const [a, b] of pairs) {
        const ca = c.asym !== undefined ? c.asym : a.chain;
        const cb = c.asym !== undefined ? c.asym : b.chain;
        const ti = chainOrderedTokens[ca][a.index];
        const tj = chainOrderedTokens[cb][b.index];
        contactMap[ti * n + tj] = weight;
        contactMap[tj * n + ti] = weight;
        contactMapMask[ti * n + tj] = 1;
        contactMapMask[tj * n + ti] = 1;
        anyKnown = true;
      }
    } else if (c.kind === "contact") {
      const weight = c.weight ?? 1.0;
      if (typeof weight !== "number" || !Number.isFinite(weight)) {
        throw new Error(`${where}: weight must be a finite number`);
      }
      const i = resolveEnd(c.token1, `${where} token1`);
      const j = resolveEnd(c.token2, `${where} token2`);
      if (i === j) {
        throw new Error(`${where}: self-contact on token ${i} is not allowed`);
      }
      contactMap[i * n + j] = weight;
      contactMap[j * n + i] = weight;
      contactMapMask[i * n + j] = 1;
      contactMapMask[j * n + i] = 1;
      anyKnown = true;
    } else if (c.kind === "contactMatrix") {
      if (c.contactMap?.length !== n * n || c.contactMapMask?.length !== n * n) {
        throw new Error(`${where}: contactMatrix expects length ${n * n} arrays`);
      }
      for (let i = 0; i < n; i += 1) {
        for (let j = i; j < n; j += 1) {
          const pij = i * n + j;
          const pji = j * n + i;
          const mijRaw = c.contactMapMask[pij];
          const mjiRaw = c.contactMapMask[pji];
          if (!Number.isFinite(mijRaw) || !Number.isFinite(mjiRaw)) {
            throw new Error(`${where}: contactMapMask contains non-finite value at (${i}, ${j})`);
          }
          const mij = mijRaw > 0;
          const mji = mjiRaw > 0;
          if (!mij && !mji) continue;
          if (i === j) {
            throw new Error(`${where}: diagonal contact at (${i}, ${i}) is not allowed`);
          }
          const vij = c.contactMap[pij];
          const vji = c.contactMap[pji];
          if ((mij && !Number.isFinite(vij)) || (mji && !Number.isFinite(vji))) {
            throw new Error(`${where}: contactMap contains non-finite value at (${i}, ${j})`);
          }
          if (mij && mji && vij !== vji) {
            throw new Error(`${where}: contactMap is asymmetric at (${i}, ${j}) (${vij} !== ${vji})`);
          }
          // Mirror cleanly when only one triangle is populated; both triangles agree when both are masked.
          const v = mij ? vij : vji;
          contactMap[pij] = v;
          contactMap[pji] = v;
          contactMapMask[pij] = 1;
          contactMapMask[pji] = 1;
          anyKnown = true;
        }
      }
    } else {
      throw new Error(`${where}: nucleo1 supports secondaryStructure, contact, and contactMatrix constraints (got ${c.kind})`);
    }
  });
  // Deliberate: an all-dots secondaryStructure sets no known pairs (anyKnown === false) and folds unconditioned.
  return anyKnown ? { contactMap, contactMapMask } : {};
}

/**
 * The constraint features `family` reads, written onto `batch`. A family that was not trained on constraints
 * refuses them rather than folding as if there were none.
 *
 * @param {object} batch featuriseProtein's batch
 * @param {Array} constraints resolved constraints (see the header)
 * @param {?string} family a CONSTRAINT_FAMILIES value, or null for a model trained with neither
 * @param {string} [model] the model's name, for the refusal
 */
export function applyConstraints(batch, constraints, family, model = "this model") {
  if (constraints === undefined || constraints === null || constraints.length === 0) return batch;
  if (family !== "boltz2" && family !== "chai1" && family !== "nucleo") {
    throw new Error(`${model} was not trained with pocket or contact conditioning and cannot honour the job's`
      + " constraints; boltz2, chai1, and nucleo1 take contact/secondary-structure constraints");
  }
  if (family === "nucleo") {
    Object.assign(batch, nucleoFeatures(batch, constraints));
    return batch;
  }
  constraints.forEach((c, k) => {
    if (c.kind !== "pocket" && c.kind !== "contact") throw new Error(`constraints[${k}]: kind ${c.kind}`);
    checkCommon(c, `constraints[${k}]`);
    if (c.kind === "pocket" && (!Array.isArray(c.contacts) || c.contacts.length === 0)) {
      throw new Error(`constraints[${k}]: a pocket needs at least one contact residue`);
    }
  });
  Object.assign(batch, family === "boltz2" ? boltz2Features(batch, constraints) : chai1Features(batch, constraints));
  return batch;
}

/**
 * The per-pair term a constraint adds, as a small table and an index into it: every pair's term depends only on its
 * (class, distance) - boltz2 - or (contact distance, pocket distance) - chai-1 -, so the distinct ones are a handful
 * of vectors and the device adds `table[index[pair]]`. Built on the host from the site's own weights; a 128-wide
 * linear over a few rows, which no profile here would see.
 *
 * boltz2 (af3-any-model evoformer.boltz2_contact_conditioning): UNSPECIFIED and UNSELECTED bypass the encoder for a
 * learned constant each; a restraint class runs it, `encoder([onehot(class - 2), tn, cos(2 pi (tn W_f + b_f))])` with
 * tn = (d - 4) / 16. The term REPLACES the unspecified constant every boltz2 pair carries today, so the table's
 * entries are whole terms, not differences.
 *
 * @param {Int32Array} classes n x n
 * @param {Float32Array} threshold n x n
 * @param {{fourierWeights, fourierBias, encoderWeights, encoderBias, unspecified, unselected}} w one site's weights:
 *   fourier (1, C) and (C), encoder (3 + 1 + C, C) row-major [in][out] and (C), the two constants (C)
 * @returns {{index: Float32Array, table: Float32Array, entries: number}}
 */
export function boltz2ContactTable(classes, threshold, w) {
  const C = w.unspecified.length;
  const keys = new Map();
  const index = new Float32Array(classes.length);
  const rows = [];
  for (let p = 0; p < classes.length; p += 1) {
    const cls = classes[p];
    const d = cls >= 2 ? threshold[p] : 0;
    const key = `${cls}:${d}`;
    let at = keys.get(key);
    if (at === undefined) { at = rows.length; keys.set(key, at); rows.push([cls, d]); }
    index[p] = at;
  }
  const table = new Float32Array(rows.length * C);
  rows.forEach(([cls, d], r) => {
    const out = table.subarray(r * C, (r + 1) * C);
    if (cls < 0) return;                                          // padding: a zero one-hot, no term
    if (cls === CONTACT_CLASSES.UNSPECIFIED) { out.set(w.unspecified); return; }
    if (cls === CONTACT_CLASSES.UNSELECTED) { out.set(w.unselected); return; }
    const tn = (d - 4) / 16;
    const x = new Float64Array(3 + 1 + C);
    x[cls - 2] = 1;
    x[3] = tn;
    for (let k = 0; k < C; k += 1) x[4 + k] = Math.cos(2 * Math.PI * (tn * w.fourierWeights[k] + w.fourierBias[k]));
    for (let c = 0; c < C; c += 1) {
      let sum = w.encoderBias[c];
      for (let k = 0; k < x.length; k += 1) if (x[k] !== 0) sum += x[k] * w.encoderWeights[k * C + c];
      out[c] = sum;
    }
  });
  return { index, table, entries: rows.length };
}

/**
 * chai-1's restraint columns (af3-any-model evoformer.chai1_restraint_feature) through `chai1_restraint_trunk`
 * (14, C): each restraint an RBF over 6 radii, exp(-min(((r - d) / sigma)^2, 16)) zeroed where it clamps, times
 * (1 - mask), then the mask column minus its no-restraint value - so a pair with neither restraint adds exactly zero
 * and is table row 0. Contact radii 6..30 A, pocket 6..20 A; sigma the spacing.
 *
 * @param {Float32Array} contact n x n, -1 where none
 * @param {Float32Array} pocket n x n, -1 where none
 * @param {Float32Array} weights (14, C) row-major
 */
export function chai1RestraintTable(contact, pocket, weights) {
  const C = weights.length / 14;
  const rbf = (d, lo, hi) => {
    const out = new Float64Array(7);
    if (d === -1) return out;                                     // mask 1: rbf zeroed, mask column 1 - 1 = 0
    const sigma = (hi - lo) / 5;
    for (let k = 0; k < 6; k += 1) {
      const x = Math.min(((lo + k * sigma - d) / sigma) ** 2, 16);
      out[k] = x === 16 ? 0 : Math.exp(-x);
    }
    out[6] = -1;                                                  // mask 0, minus the no-restraint 1
    return out;
  };
  const keys = new Map([["-1:-1", 0]]);
  const rows = [[-1, -1]];
  const index = new Float32Array(contact.length);
  for (let p = 0; p < contact.length; p += 1) {
    const key = `${contact[p]}:${pocket[p]}`;
    let at = keys.get(key);
    if (at === undefined) { at = rows.length; keys.set(key, at); rows.push([contact[p], pocket[p]]); }
    index[p] = at;
  }
  const table = new Float32Array(rows.length * C);
  rows.forEach(([dc, dp], r) => {
    if (r === 0) return;
    const f = [...rbf(dc, 6, 30), ...rbf(dp, 6, 20)];
    for (let c = 0; c < C; c += 1) {
      let sum = 0;
      for (let k = 0; k < 14; k += 1) sum += f[k] * weights[k * C + c];
      table[r * C + c] = sum;
    }
  });
  return { index, table, entries: rows.length };
}
