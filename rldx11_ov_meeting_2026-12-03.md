# RLDX-1.1 OpenVINO: sync on the OpenVINO optimization work (2026-12-03)

Scope: `RLWRLD/RLDX-1.1-FT-ROBOCASA`, OpenVINO on the Intel Arc B390 iGPU. The optimizations come from
Chon-Ming's workspace, shared with us as `RLWRLD-RLDX-1.1-ROBOCASA-main` ("RLWRLD" in the name is the model's
publisher). Details, commands and logs are in
[rldx11_ov_int8_report.md](rldx11_ov_int8_report.md#robocasa-export-optimizations-from-chon-ming-2026-12-01).

## Hardware being compared

Both sides measure on the same iGPU, the **Arc B390 (Xe3)** of Panther Lake. The B580 (discrete, Chon-Ming's
`arl` box, used for the README numbers of the workspace) and our B70 are left out of the comparison.

| | Chon-Ming | Ours |
|---|---|---|
| Box | Robinson (Panther Lake) | ASUS NUC, Core Ultra X7 358H (Panther Lake) |
| GPU | Arc B390 iGPU, Xe3, 96 EUs (arch 30.0.4, from Chon-Ming's patch notes) | Arc B390 iGPU, Xe3, 96 EUs (OpenVINO: `arch=v30.0.4`) |
| Memory | 9600 MT/s (about 154 GB/s if 128-bit) | 32 GB LPDDR5, 8533 MT/s, 8 × 16-bit channels (about 137 GB/s) |
| OpenVINO | source build at `2abe4c9` (+ Chon-Ming's plugin patches for the last stage) | pip 2026.4.1; source build at `2abe4c9` + Chon-Ming's plugin patches for the last stage |
| Graphs | `backbone` + `denoise`, bf16 weights | one graph, f16 weights |
| Timing | per graph, summed | `get_action` end to end (includes about 1.5 ms host time) |

## Progress since last sync

1. **Export optimizations ported into RLDX-1 (`dev-1.1`).** The changes went into the model code instead of
   monkey-patches and IR rewrites, so they work for f16 and INT8 IRs and for other checkpoints:
   - static-shape scatter instead of `masked_scatter` (no `NonZero`), for the image scatter and the layer-4
     motion slot;
   - one batched vision attention over the 12 images;
   - vision q/k/v split into three projections at export (Chon-Ming's IR rewrite that folds the qkv split);
   - additive text-attention mask (Chon-Ming's IR rewrite of the boolean SDPA masks);
   - K-pad through `--hidden-alignment 128`.

   All are exact in fp32. Open-loop parity is unchanged (B70: f16 3.0e-2 max / 2.0e-4 mean; INT8 asym
   8.3e-2 / 9.1e-4, inside the `any:fp8` bar).
2. **New finding: the OpenVINO GPU plugin fuses SDPA only for 4D inputs with a non-boolean mask.** 5D GQA
   attention (`enable_gqa`) and the 5D shape the transformers SDPA wrapper produces for batched vision were
   decomposed into MatMul + Softmax + Transpose. Our text attention had never run fused, even in the original
   IR. All 93 attentions are now 4D and fused.
3. **B390 results** (below): about -11 % for INT8 and -7 % for f16 with export optimizations only. Chon-Ming's
   plugin patches on top (same IRs, no re-export): INT8 sym 224.6 ms (-9.4 %), INT8 asym 232.6 ms (-7.6 %).
   On the B70 the same build gives INT8 sym 71.8 ms and INT8 asym 75.1 ms (asym 78.3 → 75.1 ms, -4.1 %).
4. **Accuracy (B70, closed loop, IRs before these optimizations):** RoboCasa INT8 asym 71.8 % (1,200
   episodes); GR-1 INT8 asym 58.75 % and f16 57.4 % (upstream 60.3 %, gaps not significant); LIBERO INT8
   97.25 %. The optimized IRs have not been run closed loop yet.

## B390: Chon-Ming vs ours

| Variant | Stage | Chon-Ming (Robinson) | Ours (ASUS PTL) |
|---|---|---|---|
| bf16 / f16 | stock | 262 + 96 = 358 ms | 395.1 ms |
| | + export optimizations | ≈ 326 ms (-8.9 %) | **368.7 ms (-6.7 %)** |
| | + OV plugin patches | ≈ 311 ms | not applied |
| INT8 sym | stock | 203.9 + 53.5 = 257.4 ms | 279.0 ms |
| | + export optimizations | ≈ 207.3 ms (-19.5 %) | **247.9 ms (-11.1 %)** |
| | + OV plugin patches | 137 + 53.5 = 190.5 ms | **224.6 ms (-9.4 %)** |
| INT8 asym | stock | — | 283.0 ms |
| | + export optimizations | — | **251.7 ms (-11.1 %)** |
| | + OV plugin patches | 197.8 ms | **232.6 ms (-7.6 %)** |

Notes on the numbers:
- Our f16 and INT8 sym "stock" rows are from 2026-11-18 (1/16 IRs) and were not re-measured. The INT8 asym
  stock number from that day was 3 % above its idle re-measurement, so those two gains may be overstated by
  up to 3 points.
- Chon-Ming's INT8 export-optimization step includes K-pad. Without it, the int8 GEMMs with K = 4304 and 10928
  fall back to bf16/f16. Our stock IR already had `--hidden-alignment 64`, so that gain is already in our stock
  number and not in our export-optimization step.
- **With the plugin patches:** INT8 sym 190.5 ms (Chon-Ming) vs 224.6 ms (ours), INT8 asym 197.8 vs 232.6 ms;
  both about 18 % apart. The patches gave us -9.4 % (sym) against -8.1 % for Chon-Ming (207.3 → 190.5 ms), so
  the remaining gap comes from the stages before them.
- **Export optimizations only, stock OpenVINO on both sides:** INT8 sym 207.3 ms (Chon-Ming) vs 247.9 ms (ours),
  a 20 % gap. At stock the gap was 8 % (257.4 vs 279.0). Robinson has about 12.5 % more memory bandwidth
  (9600 vs 8533 MT/s, if both buses are 128-bit), which roughly covers the stock gap on a bandwidth-bound
  model but not the 20 %. The other causes are on the next list.

Where our INT8 asym time goes on the B390 (`PERF_COUNT`, device time 242.1 ms):

| Op | Time | Targeted by Chon-Ming's OpenVINO plugin patch |
|---|---|---|
| INT8 GEMM (`FullyConnectedCompressed`) | 141.6 ms | oneDNN int8 GEMM tuning for Xe3 (about 8 % of the backbone on Robinson) |
| Transpose (`permute_ref`) | 21.5 ms | none; 6.7 ms is the motion block's `stss_transformation` |
| DynamicQuantize (421 separate kernels) | 15.9 ms | int8 activation quantization fused into the LayerNorm / RMSNorm kernels |
| SDPA (`ocl::sdpa::opt`) | 15.6 ms | Xe3 SDPA tile tuning, if our graph runs the XMX micro kernel (not known yet, see question 3) |
| ScatterElementsUpdate (reference kernel) | 10.8 ms | faster ScatterElementsUpdate kernel (row sum without atomics) |

## Questions for Chon-Ming

1. Are the 358 / 257.4 / 190.5 ms numbers from the Robinson box, and is 197.8 ms (INT8 asym, all patches)
   from the same box?
2. How were the OV models timed: `benchmark_app` or a Python loop, real or random inputs, iterations, latency hint,
   power profile (AC, performance mode)?
3. Your OpenVINO plugin patches (`patches/ov/` in your workspace; the gains need a custom OpenVINO build):
   - Are they going into OpenVINO itself, and which release are we targeting?
   - The GPU plugin runs SDPA one of two ways: a generic OpenCL kernel, or a micro kernel that uses the XMX
     matrix engines. It picks one by itself, and the profiler reports `ocl::sdpa::opt` for both. Your Xe3
     tile tuning only changes the micro kernel. How did you confirm your graph runs it (debug build with
     `OV_GPU_VERBOSE`, or a kernel trace)? We want to check the same on our NUC.
4. Did you set any OpenVINO properties on the iGPU (`DYNAMIC_QUANTIZATION_GROUP_SIZE`, `DQ_I8_GROUP_SIZE`,
   cache settings)? Your `BUILD.md` mentions `DQ_I8_GROUP_SIZE` on ptl-test.

## Points to align

| Topic | Proposal |
|---|---|
| Benchmark protocol | One table format per run: backbone / denoise / total / host, device, memory MT/s, driver, OpenVINO build, precision hint, inputs, iterations |
| Cross-check | Swap IRs: our `rldx11_robocasa_ov_a128_opt_int8{asym,sym}` on Robinson; Chon-Ming's optimized IR (stock and patched OpenVINO) on our NUC |
| K-pad | Is 128 required on Xe3? If yes, export with `--hidden-alignment 128` everywhere (no cost on the B70) |
| INT8 mode | Ship INT8 asym unless sym passes the accuracy bar; asym costs about 4 ms on the B390 |


## Action items (to agree in the meeting)

| Item | Owner |
|---|---|
| Re-measure f16 and INT8 sym stock IRs on the idle NUC (current VL-row IRs) | us |
| Profile the optimized f16 and INT8 sym IRs on the B390 | Asaad |
| INT8 sym parity on the optimized IR | us |
| Closed-loop RoboCasa on `rldx11_robocasa_ov_a128_opt_int8asym` (and f16) | us |
| Re-export GR-1 and LIBERO with the full optimizations (export opt + plugin patches) | us |
| Build OpenVINO with Chon-Ming's plugin patches (ScatterElementsUpdate kernel, int8 quantization fused into norms, and the oneDNN int8 GEMM tuning on the B390); measure INT8 sym and asym on the NUC and the B70 | us, with Chon-Ming's build notes (NUC and B70 done 2026-12-03; `PERF_COUNT` profile open) |
| Run our optimized IRs on Robinson with the same protocol as Chon-Ming's B390 numbers | Chon-Ming |
