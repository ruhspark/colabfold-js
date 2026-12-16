/**
 * Nucleo's RnaTemplateEmbedder on WebGPU (Supplementary Algorithm 3, `empty_returns_zero=True`).
 *
 * Exact no-op when no RNA template slots are supplied. Otherwise:
 *   1. sRow = targetFeat @ W_sRow, sCol = targetFeat @ W_sCol
 *   2. For each slot:
 *        act[i, j] = sRow[i] + sCol[j] + pair[i, j] + W_d[bin(dist)] + dist * W_d_raw
 *        act = pairTrack_2x(act)          (reuses pair-track.js)
 *        accum += layerNorm(act)
 *   3. pair += (accum / n_templates) @ W_final   (in-place residual add, NO relu)
 */
import { templateTransitionFactor } from "../../../cpu/af3/trunk/template.js";
import { normalizeRnaTemplateSlots, packRnaTemplateSlot } from "../../../shared/af3/featurise/rna-template.js";
import { GpuBufferAllocator } from "../../runtime/allocator.js";
import { deviceTuning, shapedKnob } from "../../runtime/device-profile.js";
import { residencyAllowed } from "../../runtime/device-memory.js";
import { pipelineCacheForDevice, settleAll } from "../../runtime/pipeline-cache.js";
import { QueuePacer } from "../../runtime/queue-pacing.js";
import { residentWeightBuffer } from "../../runtime/resident.js";
import { storageBytes } from "../../runtime/storage.js";
import { residentPairTrackOnDevice } from "../weights/pair-track-device-weights.js";
import { allocateGridProjectMatrix, gridProjectMatrixConfig } from "./grid-project-matrix.js";
import {
  GRID_WIDTH, UNPACKED_PAIR_SCRATCH, compilePairTrack, encodePairTrack, packPairTrackWeights,
} from "./pair-track.js";

function createRnaTemplateShaders({ tokens, channels, targetFeatWidth, distanceBins, slotCount, epsilon }) {
  const pairs = tokens * tokens;
  const wSColOffset = targetFeatWidth * channels;
  const wDRawOffset = distanceBins * channels;
  const wFinalOffset = 2 * channels;
  const invSlots = 1.0 / slotCount;

  const sRowCol = `
const TOKENS: u32 = ${tokens}u;
const C: u32 = ${channels}u;
const TF_W: u32 = ${targetFeatWidth}u;
const W_SCOL: u32 = ${wSColOffset}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> target_feat: array<f32>;
@group(0) @binding(1) var<storage, read> w_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_rc: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x + id.y * GRID_WIDTH * 64u;
  if (idx >= TOKENS * C) { return; }
  let i = idx / C;
  let c = idx % C;
  let tf_base = i * TF_W;
  var sum_row = 0.0;
  var sum_col = 0.0;
  for (var k = 0u; k < TF_W; k += 1u) {
    let x = target_feat[tf_base + k];
    sum_row += x * w_src[k * C + c];
    sum_col += x * w_src[W_SCOL + k * C + c];
  }
  out_rc[idx] = sum_row;
  out_rc[TOKENS * C + idx] = sum_col;
}`;

  const slotInit = `
const TOKENS: u32 = ${tokens}u;
const PAIRS: u32 = ${pairs}u;
const C: u32 = ${channels}u;
const W_DRAW: u32 = ${wDRawOffset}u;
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> pair: array<f32>;
@group(0) @binding(1) var<storage, read> s_rc: array<f32>;
@group(0) @binding(2) var<storage, read> slot_geom: array<f32>;
@group(0) @binding(3) var<storage, read> w_dist: array<f32>;
@group(0) @binding(4) var<storage, read_write> act: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x + id.y * GRID_WIDTH * 64u;
  if (idx >= PAIRS * C) { return; }
  let p = idx / C;
  let c = idx % C;
  let i = p / TOKENS;
  let j = p % TOKENS;
  let bin_plus_one = i32(slot_geom[p * 2u]);
  let dist = slot_geom[p * 2u + 1u];
  var v = s_rc[i * C + c] + s_rc[TOKENS * C + j * C + c] + pair[idx] + dist * w_dist[W_DRAW + c];
  if (bin_plus_one > 0) {
    v += w_dist[u32(bin_plus_one - 1) * C + c];
  }
  act[idx] = v;
}`;

  const lnAccum = `
const PAIRS: u32 = ${pairs}u;
const C: u32 = ${channels}u;
const EPSILON: f32 = ${epsilon};
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> w_out: array<f32>;
@group(0) @binding(2) var<storage, read_write> accum: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let p = id.x + id.y * GRID_WIDTH * 64u;
  if (p >= PAIRS) { return; }
  let base = p * C;
  var mean = 0.0;
  for (var c = 0u; c < C; c += 1u) { mean += act[base + c]; }
  mean /= f32(C);
  var sq = 0.0;
  for (var c = 0u; c < C; c += 1u) {
    let d = act[base + c] - mean;
    sq += d * d;
  }
  let inv = inverseSqrt(sq / f32(C) + EPSILON);
  for (var c = 0u; c < C; c += 1u) {
    let y = (act[base + c] - mean) * inv * w_out[c] + w_out[C + c];
    accum[base + c] += y;
  }
}`;

  const outAdd = `
const PAIRS: u32 = ${pairs}u;
const C: u32 = ${channels}u;
const W_FINAL: u32 = ${wFinalOffset}u;
const INV_SLOTS: f32 = ${invSlots};
const GRID_WIDTH: u32 = ${GRID_WIDTH}u;

@group(0) @binding(0) var<storage, read> accum: array<f32>;
@group(0) @binding(1) var<storage, read> w_out: array<f32>;
@group(0) @binding(2) var<storage, read_write> pair: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x + id.y * GRID_WIDTH * 64u;
  if (idx >= PAIRS * C) { return; }
  let p = idx / C;
  let c = idx % C;
  let base = p * C;
  var sum = 0.0;
  for (var k = 0u; k < C; k += 1u) {
    sum += (accum[base + k] * INV_SLOTS) * w_out[W_FINAL + k * C + c];
  }
  pair[idx] += sum;
}`;

  return { sRowCol, slotInit, lnAccum, outAdd };
}

export class NucleoRnaTemplateEmbedderGpu {
  constructor(device, options = {}) {
    this.device = device;
    this.options = options;
    this.allocator = new GpuBufferAllocator(device);
    this.pipelines = pipelineCacheForDevice(device);
    this.residentWeights = options.residentWeights ?? residencyAllowed(device);
  }

  async run(input, weights, dialect, options = {}) {
    const tokens = input.tokens;
    const compileOnly = options.compileOnly === true;
    const slots = compileOnly ? [] : normalizeRnaTemplateSlots(input.slots ?? input.templateSlots, tokens);
    if (!compileOnly && slots.length === 0) return undefined;

    const pairs = tokens * tokens;
    const C = weights.channels;
    const targetFeatWidth = weights.targetFeatWidth;
    const distanceBins = weights.distanceBins;
    const slotCount = compileOnly ? Math.max(1, input.templates ?? 1) : slots.length;
    const epsilon = options.epsilon ?? 1e-5;
    const variance = options.variance ?? "fast";
    const pairBuffer = options.pairBuffer;
    if (!compileOnly && (pairBuffer === undefined || options.validation === undefined)) {
      throw new Error("NucleoRnaTemplateEmbedderGpu requires options.pairBuffer and options.validation");
    }

    const sources = createRnaTemplateShaders({
      tokens, channels: C, targetFeatWidth, distanceBins, slotCount, epsilon,
    });
    const base = `nucleo-rna-tpl:${tokens}:c${C}:tf${targetFeatWidth}:b${distanceBins}:s${slotCount}:${epsilon}:${variance}:${dialect.swapTransposedBias}`;
    const compiling = Object.fromEntries(Object.entries(sources).map(
      ([name, src]) => [name, this.pipelines.get(`${base}:${name}`, src)]));

    const pairWeightPrecision = options.pairWeightPrecision ?? "f32";
    const trackCompiling = compilePairTrack(this.pipelines, {
      triangleProjectTile: shapedKnob(deviceTuning(this.device).trianglePairProjectTile),
      triangleProjectOutColumns: deviceTuning(this.device).triangleProjectOutColumns,
      scratchStorage: UNPACKED_PAIR_SCRATCH,
      n: tokens, channels: C,
      transitionFactor: templateTransitionFactor(weights.blocks[0].pairTransition, C),
      weightPrecision: pairWeightPrecision,
      sample: weights.blocks[0], epsilon, variance, dialect, base: `${base}:track`,
      gridProjectMatrix:
        (options.pairMatrixKernels ?? this.options?.pairMatrixKernels) !== false
        && gridProjectMatrixConfig(this.device),
      sequentialTriangle: options.sequentialTriangle ?? deviceTuning(this.device).sequentialTriangle ?? true,
      sequentialGroups: options.sequentialGroups,
      sequentialChunkBytes: options.sequentialChunkBytes,
      sequentialContractWork: options.sequentialContractWork,
      sequentialHiddenParts: 1,
      ...(options.forceCompact === true ? { forceCompact: true } : {}),
      maxComputeWorkgroupStorageSize: this.device.limits.maxComputeWorkgroupStorageSize,
    });
    const [compiled, trackPipelines] = await Promise.all([settleAll(compiling), trackCompiling]);
    if (compileOnly) return undefined;

    const gridProjectMatrix = trackPipelines.gridProjectMatrix === undefined ? undefined
      : allocateGridProjectMatrix(this.allocator, {
        ...trackPipelines.gridProjectMatrix, label: "nucleo-rna-tpl.grid-project",
      }, (a) => a);

    const gridHeads = weights.blocks[0].pairAttention1.heads;
    const storage = GPUBufferUsage.STORAGE;
    const allocations = [];
    const blockAllocations = [];
    const keep = (alloc) => { allocations.push(alloc); return alloc; };
    const spread = (groups) => [Math.min(groups, GRID_WIDTH), Math.ceil(groups / GRID_WIDTH)];

    try {
      const pair = { buffer: pairBuffer };
      const pairMask = keep(this.allocator.upload("nucleo-rna-tpl.mask", input.pairMask, storage));
      const targetFeat = keep(this.allocator.upload("nucleo-rna-tpl.target-feat", input.targetFeat, storage));

      const wSRcData = new Float32Array(weights.sRow.length + weights.sCol.length);
      wSRcData.set(weights.sRow, 0);
      wSRcData.set(weights.sCol, weights.sRow.length);
      const wSRc = keep(this.allocator.upload("nucleo-rna-tpl.w-src", wSRcData, storage));

      const wDistData = new Float32Array(weights.linearD.length + weights.linearDRaw.length);
      wDistData.set(weights.linearD, 0);
      wDistData.set(weights.linearDRaw, weights.linearD.length);
      const wDist = keep(this.allocator.upload("nucleo-rna-tpl.w-dist", wDistData, storage));

      const wOutData = new Float32Array(2 * C + weights.outputLinear.length);
      wOutData.set(weights.outputLayerNormScale, 0);
      wOutData.set(weights.outputLayerNormOffset, C);
      wOutData.set(weights.outputLinear, 2 * C);
      const wOut = keep(this.allocator.upload("nucleo-rna-tpl.w-out", wOutData, storage));

      const sRc = keep(this.allocator.allocate("nucleo-rna-tpl.s-rc", 2 * tokens * C * 4, storage));
      const act = keep(this.allocator.allocate("nucleo-rna-tpl.act", pairs * C * 4, storage));
      const accum = keep(this.allocator.allocate("nucleo-rna-tpl.accum", pairs * C * 4, storage | GPUBufferUsage.COPY_DST));
      const slotGeoms = slots.map((slot, idx) => keep(this.allocator.upload(
        `nucleo-rna-tpl.geom.${idx}`, packRnaTemplateSlot(slot, tokens), storage)));

      const attentionWidth = Math.max(C, gridHeads * (weights.blocks[0]?.pairAttention1?.dimension ?? 0));
      const scratch = [];
      for (let index = 0; index < trackPipelines.pairScratchCount; index += 1) {
        scratch.push(keep(this.allocator.allocate(
          `nucleo-rna-tpl.scratch${index}`,
          trackPipelines.pairScratchBytes(index, storageBytes(pairs * attentionWidth, UNPACKED_PAIR_SCRATCH[index])),
          storage)));
      }
      const biasBuffer = keep(this.allocator.allocate(
        "nucleo-rna-tpl.bias", (trackPipelines.gridBiasElements ?? gridHeads * pairs) * 4, storage));

      const uploadBlock = (label, data) => {
        const alloc = this.allocator.upload(label, data, storage);
        blockAllocations.push(alloc);
        return alloc;
      };
      const resident = this.residentWeights
        ? (label, key, pack, variant) => ({ buffer: residentWeightBuffer(this.device, key, label, pack, variant) })
        : (label, key, pack) => uploadBlock(label, pack());
      const blockWeights = [];
      for (const block of weights.blocks) {
        // eslint-disable-next-line no-await-in-loop
        const onDevice = await residentPairTrackOnDevice(this.device, block, {
          channels: C, pairWeightPrecision, resident: this.residentWeights,
        });
        let packed;
        const packedFor = () => (packed ??= packPairTrackWeights(
          block, C, pairWeightPrecision, true, "blocked", onDevice.want));
        const w = pairWeightPrecision;
        blockWeights.push({
          outgoing: onDevice.buffers.outgoing ?? resident("w.rna-tpl.tri.out", block, () => packedFor().outgoing, w),
          incoming: onDevice.buffers.incoming ?? resident("w.rna-tpl.tri.in", block, () => packedFor().incoming, w),
          grid1: onDevice.buffers.grid1 ?? resident("w.rna-tpl.grid1", block, () => packedFor().grid1),
          grid2: onDevice.buffers.grid2 ?? resident("w.rna-tpl.grid2", block, () => packedFor().grid2),
          transition: resident("w.rna-tpl.transition", block, () => packedFor().transition, w),
        });
      }

      options.validation.begin();
      let encoder = this.device.createCommandEncoder({ label: "nucleo-rna-tpl" });
      encoder.clearBuffer(accum.buffer, 0, pairs * C * 4);
      const batchPasses = deviceTuning(this.device).batchComputePasses !== false;
      let openPass = null;
      const endPass = () => { if (openPass !== null) { openPass.end(); openPass = null; } };
      const run = (label, pipeline, buffers, x, y = 1, z = 1) => {
        const pass = batchPasses
          ? (openPass ??= encoder.beginComputePass({ label: "nucleo-rna-tpl.pass" }))
          : encoder.beginComputePass({ label });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, this.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: buffers.map((alloc, binding) => ({
            binding,
            resource: alloc.byteOffset === undefined
              ? { buffer: alloc.buffer }
              : { buffer: alloc.buffer, offset: alloc.byteOffset, size: alloc.byteSize },
          })),
        }));
        pass.dispatchWorkgroups(x, y, z);
        if (!batchPasses) pass.end();
      };
      const send = () => {
        endPass();
        this.device.queue.submit([encoder.finish()]);
        encoder = this.device.createCommandEncoder({ label: "nucleo-rna-tpl" });
      };
      const pacer = new QueuePacer(this.device);
      const flush = () => pacer.pieceEnded(send);

      const sRcDispatch = spread(Math.ceil((tokens * C) / 64));
      const pairChanDispatch = spread(Math.ceil((pairs * C) / 64));
      const pairRowDispatch = spread(Math.ceil(pairs / 64));

      run("rna-tpl.s-rc", compiled.sRowCol, [targetFeat, wSRc, sRc], sRcDispatch[0], sRcDispatch[1]);
      for (let sIdx = 0; sIdx < slots.length; sIdx += 1) {
        run(`rna-tpl.init.${sIdx}`, compiled.slotInit,
          [pair, sRc, slotGeoms[sIdx], wDist, act], pairChanDispatch[0], pairChanDispatch[1]);
        for (let bIdx = 0; bIdx < blockWeights.length; bIdx += 1) {
          encodePairTrack({
            run, pipelines: trackPipelines, n: tokens, channels: C, gridHeads,
            pair: act, pairMask, scratch, biasBuffer, weights: blockWeights[bIdx],
            gridProjectMatrix, flush,
          });
          if (pacer.piece > 0) {
            send();
            await pacer.blockSubmitted();
          }
        }
        run(`rna-tpl.ln.${sIdx}`, compiled.lnAccum, [act, wOut, accum], pairRowDispatch[0], pairRowDispatch[1]);
      }
      run("rna-tpl.out-add", compiled.outAdd, [accum, wOut, pair], pairChanDispatch[0], pairChanDispatch[1]);
      endPass();
      this.device.queue.submit([encoder.finish()]);
      options.validation.end("nucleo rna template");
      return undefined;
    } finally {
      gridProjectMatrix?.release?.();
      for (const a of blockAllocations) a.release();
      for (const a of allocations) a.release();
    }
  }
}
