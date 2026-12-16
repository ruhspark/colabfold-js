/**
 * Nucleo's ContactMapModule on WebGPU (Supplementary Algorithm 4).
 *
 * Exact no-op when `hasContactMap(input)` is false. Otherwise:
 *   1. s_in = ln_s(s)
 *   2. s1 = targetFeat @ lin_s1, s2 = targetFeat @ lin_s2
 *   3. z_in = lin_z_in(ln_z_in(z)) + s1[i] + s2[j] + lin_contact(feats)
 *   4. s_out, z_out = Af3PairformerStackGpu(s_in, z_in)   (4 blocks, reuses pairformer-block.js)
 *   5. z += final_z(ln_z_out(z_out)),  s += final_s(ln_s_out(s_out))   (in-place residual add)
 */
import { hasContactMap, packContactMapPairs } from "../../../shared/af3/featurise/constraints.js";
import { GpuBufferAllocator } from "../../runtime/allocator.js";
import { pipelineCacheForDevice, settleAll } from "../../runtime/pipeline-cache.js";
import { Af3PairformerStackGpu } from "./pairformer-block.js";
import { GRID_WIDTH } from "./pair-track.js";

function createContactMapShaders({ tokens, pairChannels, singleChannels, targetFeatWidth, epsilon }) {
  const pairs = tokens * tokens;
  const wS2Offset = targetFeatWidth * pairChannels;
  const wContactOffset = pairChannels * pairChannels;

  const lnRows = (rows, channels, inPlace) => `
const ROWS: u32 = ${rows}u;
const C: u32 = ${channels}u;
const EPSILON: f32 = ${epsilon};
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

${inPlace
  ? `@group(0) @binding(0) var<storage, read_write> data: array<f32>;
@group(0) @binding(1) var<storage, read> w_ln: array<f32>;`
  : `@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> w_ln: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;`}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let r = id.x + id.y * GRID_WIDTH * 64u;
  if (r >= ROWS) { return; }
  let base = r * C;
  var mean = 0.0;
  for (var c = 0u; c < C; c += 1u) { mean += ${inPlace ? "data" : "src"}[base + c]; }
  mean /= f32(C);
  var sq = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let d = ${inPlace ? "data" : "src"}[base + c] - mean;
    sq += d * d;
  }
  let inv = inverseSqrt(sq / f32(C) + EPSILON);
  for (var c = 0u; c < C; c += 1u) {
    ${inPlace ? "data" : "dst"}[base + c] = (${inPlace ? "data" : "src"}[base + c] - mean) * inv * w_ln[c] + w_ln[C + c];
  }
}`;

  const s1s2 = `
const TOKENS: u32 = ${tokens}u;
const C: u32 = ${pairChannels}u;
const TF_W: u32 = ${targetFeatWidth}u;
const W_S2: u32 = ${wS2Offset}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> w_s12: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_s12: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x + id.y * GRID_WIDTH * 64u;
  if (idx >= TOKENS * C) { return; }
  let i = idx / C;
  let c = idx % C;
  let tf_base = i * TF_W;
  var sum1 = 0.0;
  var sum2 = 0.0;
  for (var k = 0u; k < TF_W; k += 1u) {
    let x = target_feat[tf_base + k];
    sum1 += x * w_s12[k * C + c];
    sum2 += x * w_s12[W_S2 + k * C + c];
  }
  out_s12[idx] = sum1;
  out_s12[TOKENS * C + idx] = sum2;
}`;

  const zBuild = `
const TOKENS: u32 = ${tokens}u;
const PAIRS: u32 = ${pairs}u;
const C: u32 = ${pairChannels}u;
const W_CONTACT: u32 = ${wContactOffset}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> z_norm: array<f32>;
@group(0) @binding(1) var<storage, read> s12: array<f32>;
@group(0) @binding(2) var<storage, read> cm_pair: array<f32>;
@group(0) @binding(3) var<storage, read> w_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> z_in: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x + id.y * GRID_WIDTH * 64u;
  if (idx >= PAIRS * C) { return; }
  let p = idx / C;
  let c = idx % C;
  let i = p / TOKENS;
  let j = p % TOKENS;
  let base = p * C;
  var sum = s12[i * C + c] + s12[TOKENS * C + j * C + c];
  for (var k = 0u; k < C; k += 1u) {
    sum += z_norm[base + k] * w_in[k * C + c];
  }
  let cm = cm_pair[p * 2u];
  let m = cm_pair[p * 2u + 1u];
  let f0 = select(0.0, 1.0, cm > 0.0);
  let f1 = select(0.0, 1.0, cm < 0.0);
  let f2 = select(0.0, 1.0, cm == 0.0 && m > 0.0);
  sum += f0 * w_in[W_CONTACT + 0u * C + c]
       + f1 * w_in[W_CONTACT + 1u * C + c]
       + f2 * w_in[W_CONTACT + 2u * C + c]
       + cm * w_in[W_CONTACT + 3u * C + c]
       + m  * w_in[W_CONTACT + 4u * C + c];
  z_in[idx] = sum;
}`;

  const linearAdd = (rows, channels) => `
const ROWS: u32 = ${rows}u;
const C: u32 = ${channels}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x + id.y * GRID_WIDTH * 64u;
  if (idx >= ROWS * C) { return; }
  let r = idx / C;
  let c = idx % C;
  let base = r * C;
  var sum = 0.0;
  for (var k = 0u; k < C; k += 1u) {
    sum += src[base + k] * weight[k * C + c];
  }
  dst[idx] += sum;
}`;

  return {
    lnSIn: lnRows(tokens, singleChannels, false),
    lnZIn: lnRows(pairs, pairChannels, false),
    s1s2,
    zBuild,
    lnZOutInPlace: lnRows(pairs, pairChannels, true),
    lnSOutInPlace: lnRows(tokens, singleChannels, true),
    addZOut: linearAdd(pairs, pairChannels),
    addSOut: linearAdd(tokens, singleChannels),
  };
}

export class NucleoContactMapGpu {
  constructor(device, options = {}) {
    this.device = device;
    this.options = options;
    this.allocator = new GpuBufferAllocator(device);
    this.pipelines = pipelineCacheForDevice(device);
  }

  async run(input, weights, dialect, options = {}) {
    if (!hasContactMap(input)) return undefined;
    const tokens = input.tokens;
    const pairs = tokens * tokens;
    const C = weights.pairChannels;
    const Cs = weights.singleChannels;
    const targetFeatWidth = weights.targetFeatWidth;
    const epsilon = options.epsilon ?? 1e-5;
    const pairBuffer = options.pairBuffer;
    const singleBuffer = options.singleBuffer;
    if (pairBuffer === undefined || singleBuffer === undefined || options.validation === undefined) {
      throw new Error("NucleoContactMapGpu requires options.pairBuffer, options.singleBuffer, and options.validation");
    }

    const sources = createContactMapShaders({
      tokens, pairChannels: C, singleChannels: Cs, targetFeatWidth, epsilon,
    });
    const base = `nucleo-cm:${tokens}:cz${C}:cs${Cs}:tf${targetFeatWidth}:${epsilon}`;
    const compiled = await settleAll(Object.fromEntries(Object.entries(sources).map(
      ([name, src]) => [name, this.pipelines.get(`${base}:${name}`, src)])));

    const storage = GPUBufferUsage.STORAGE;
    const allocations = [];
    const preStackAllocations = [];
    const keep = (alloc) => { allocations.push(alloc); return alloc; };
    const keepPre = (alloc) => { preStackAllocations.push(alloc); return alloc; };
    const spread = (groups) => [Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH)];

    const runPass = (encoder, label, pipeline, buffers, [x, y]) => {
      const pass = encoder.beginComputePass({ label });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((alloc, binding) => ({ binding, resource: { buffer: alloc.buffer } })),
      }));
      pass.dispatchWorkgroups(x, y);
      pass.end();
    };

    try {
      const pair = { buffer: pairBuffer };
      const single = { buffer: singleBuffer };

      const zIn = keep(this.allocator.allocate("nucleo-cm.z-in", pairs * C * 4, storage | GPUBufferUsage.COPY_SRC));
      const sIn = keep(this.allocator.allocate("nucleo-cm.s-in", tokens * Cs * 4, storage | GPUBufferUsage.COPY_SRC));

      // Pre-stack buffers (released immediately after zIn/sIn are populated so they don't overlap stack scratch).
      const targetFeat = keepPre(this.allocator.upload("nucleo-cm.target-feat", input.targetFeat, storage));
      const cmPair = keepPre(this.allocator.upload(
        "nucleo-cm.cm-pair", packContactMapPairs(input.contactMap, input.contactMapMask, tokens), storage));
      const wLnS = keepPre(this.allocator.upload("nucleo-cm.w-lns",
        Float32Array.from([...weights.lnSScale, ...weights.lnSOffset]), storage));
      const wLnZ = keepPre(this.allocator.upload("nucleo-cm.w-lnz",
        Float32Array.from([...weights.lnZInScale, ...weights.lnZInOffset]), storage));
      const wS12Data = new Float32Array(weights.linS1.length + weights.linS2.length);
      wS12Data.set(weights.linS1, 0);
      wS12Data.set(weights.linS2, weights.linS1.length);
      const wS12 = keepPre(this.allocator.upload("nucleo-cm.w-s12", wS12Data, storage));
      const wInData = new Float32Array(weights.linZIn.length + weights.linContact.length);
      wInData.set(weights.linZIn, 0);
      wInData.set(weights.linContact, weights.linZIn.length);
      const wIn = keepPre(this.allocator.upload("nucleo-cm.w-in", wInData, storage));
      const s12 = keepPre(this.allocator.allocate("nucleo-cm.s12", 2 * tokens * C * 4, storage));
      const zNorm = keepPre(this.allocator.allocate("nucleo-cm.z-norm", pairs * C * 4, storage));

      options.validation.begin();
      const encIn = this.device.createCommandEncoder({ label: "nucleo-cm.in" });
      runPass(encIn, "nucleo-cm.ln-s", compiled.lnSIn, [single, wLnS, sIn], spread(Math.ceil(tokens / 64)));
      runPass(encIn, "nucleo-cm.ln-z", compiled.lnZIn, [pair, wLnZ, zNorm], spread(Math.ceil(pairs / 64)));
      runPass(encIn, "nucleo-cm.s1s2", compiled.s1s2, [targetFeat, wS12, s12], spread(Math.ceil((tokens * C) / 64)));
      runPass(encIn, "nucleo-cm.z-build", compiled.zBuild, [zNorm, s12, cmPair, wIn, zIn],
        spread(Math.ceil((pairs * C) / 64)));
      this.device.queue.submit([encIn.finish()]);
      options.validation.end("nucleo contact map input");

      for (const a of preStackAllocations) a.release();
      preStackAllocations.length = 0;

      // 4-block PairformerStack reusing Af3PairformerStackGpu + shared scratchAllocator.
      await new Af3PairformerStackGpu(this.device, this.options).run(
        { pairMask: input.pairMask, seqMask: input.seqMask, tokens },
        weights.blocks, dialect, {
          ...options,
          onBlock: undefined, onBlockDone: undefined,
          pairBuffer: zIn.buffer, singleBuffer: sIn.buffer,
          deferReadback: true,
        });

      // Output LayerNorm (in-place on zIn/sIn) + final projection residual add into pair/single.
      const wLnZOut = keep(this.allocator.upload("nucleo-cm.w-lnz-out",
        Float32Array.from([...weights.lnZOutScale, ...weights.lnZOutOffset]), storage));
      const wLnSOut = keep(this.allocator.upload("nucleo-cm.w-lns-out",
        Float32Array.from([...weights.lnSOutScale, ...weights.lnSOutOffset]), storage));
      const wFinalZ = keep(this.allocator.upload("nucleo-cm.w-final-z", weights.finalZ, storage));
      const wFinalS = keep(this.allocator.upload("nucleo-cm.w-final-s", weights.finalS, storage));

      options.validation.begin();
      const encOut = this.device.createCommandEncoder({ label: "nucleo-cm.out" });
      runPass(encOut, "nucleo-cm.ln-z-out", compiled.lnZOutInPlace, [zIn, wLnZOut], spread(Math.ceil(pairs / 64)));
      runPass(encOut, "nucleo-cm.ln-s-out", compiled.lnSOutInPlace, [sIn, wLnSOut], spread(Math.ceil(tokens / 64)));
      runPass(encOut, "nucleo-cm.add-z", compiled.addZOut, [zIn, wFinalZ, pair], spread(Math.ceil((pairs * C) / 64)));
      runPass(encOut, "nucleo-cm.add-s", compiled.addSOut, [sIn, wFinalS, single], spread(Math.ceil((tokens * Cs) / 64)));
      this.device.queue.submit([encOut.finish()]);
      options.validation.end("nucleo contact map output");
      return undefined;
    } finally {
      for (const a of preStackAllocations) a.release();
      for (const a of allocations) a.release();
    }
  }
}
