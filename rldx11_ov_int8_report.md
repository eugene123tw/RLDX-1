# RLDX-1.1 on OpenVINO (Intel Arc Pro B70): INT8 report

Date: 2026-11-18, last updated 2026-12-21 (export optimizations, OV plugin patches, GR-1 full runs,
RoboCasa INT8 sym closed loop on the optimized IR, Chon-Ming's 2026-12-09 workspace update, B390 and B70
latency and RoboCasa INT8 sym and f16 closed loop on his new `c9a0929` build, upstream OpenVINO PR status,
OpenVINO 2027.0.0 now required and built from Chon-Ming's patch series, zero-length slice guard dropped,
RoboCasa torch bf16 `compile` baseline).
Code: branch `dev-1.1-chon-ming` of `eugene123tw/RLDX-1` (upstream `v1.1.0` + the export changes listed
below). Checkpoints: `RLWRLD/RLDX-1.1-FT-LIBERO-IMG`, `RLDX-1.1-FT-ROBOCASA` and `RLDX-1.1-FT-GR1`, exported
from the upstream model with `RLDX-1/run_scripts/export/rldx_openvino.py`. Devices: Arc Pro B70 (`GPU.0`)
for everything, Arc B390 iGPU for latency only.

## TL;DR

LIBERO (`RLDX-1.1-FT-LIBERO-IMG`, 1/16-rescale IRs from before the export optimizations):

| | OV f16 (B70) | **OV INT8 (B70)** |
|---|---|---|
| `get_action` median, batch 1 | 54.7 ms | **38.5 ms (-30 %)** |
| Open-loop parity vs torch fp32 (max \|diff\| normalized) | 2.6e-2 | 1.07e-1 |
| LIBERO closed loop (40 tasks × 10 ep) | 97.5 % (390/400) | **97.25 % (389/400)** |
| IR size | 12 GB | 5.7 GB |

INT8 is 30 % faster and loses no measurable closed-loop accuracy: 389/400 vs 390/400 for f16 on the same
protocol, a single episode, well inside run-to-run noise. Both are close to the 97.9 % upstream reports for
`RLDX-1.1-FT-LIBERO` (a different checkpoint and episode count). The open-loop parity max-diff misses
our 5e-2 bar, but mean error and cosine are small, and the closed loop shows no practical loss.

RoboCasa (`RLDX-1.1-FT-ROBOCASA`, full upstream protocol, 1,200 episodes, run on a second B70 machine):
INT8 asym scores **71.8 %**, between upstream's 73.1 % `compile` and 71.4 % `any:fp8` on Thor, at
89.1 ms per call vs 106.8 ms for f16.

RoboCasa export optimizations (2026-12-01, ported from Chon-Ming's OpenVINO workspace, see
[RoboCasa export optimizations from Chon-Ming](#robocasa-export-optimizations-from-chon-ming-2026-12-01)): f16 **107.3 → 97.4 ms
(-9 %)**, INT8 asym **89.7 → 78.3 ms (-13 %)** on the B70, open-loop parity unchanged within noise.
On the Arc B390 iGPU, INT8 asym goes **283.0 → 251.7 ms (-11 %)**, INT8 sym 279.0 → 247.9 ms (-11 %) and
f16 395.1 → 368.7 ms (-7 %). Chon-Ming's OpenVINO plugin patches on top (source build `2abe4c9`, same IRs):
B70 INT8 sym **71.8 ms**, INT8 asym **75.1 ms**; B390 INT8 sym **224.6 ms**, INT8 asym **232.6 ms**, f16 **346.1 ms**.
The fastest of these, INT8 sym on the optimized IR with the plugin patches, scores **72.8 %** on the full
RoboCasa protocol (1,200 episodes), against 71.8 % for the unoptimized INT8 asym IR and upstream's 73.1 %
`compile`: neither the optimizations, the patches nor sym weights cost accuracy. All other closed-loop
results use IRs from before the optimizations.

Chon-Ming's 2026-12-09 update moves his IR rewrites into a 9-patch OpenVINO series on a new base (`c9a0929`):
B390 INT8 sym 130.6 ms backbone + 51.4 ms denoise, 71.4 % on the full RoboCasa protocol. Our IRs run on it
without a re-export. On our B390 it brings INT8 sym to **214.1 ms** (from 224.6 ms on the old patches) and
INT8 asym to **219.9 ms** (from 232.6 ms); see [Chon-Ming's workspace update](#chon-mings-workspace-update-2026-12-09).
A layout fix in our batched vision attention (2026-12-11) removes 81 standalone Transpose kernels: B390 INT8
sym **214.1 → 200.1 ms** per `get_action`. On the same NUC, Chon-Ming's own IR takes 212.5 ms per policy step;
his "198 ms" is the `benchmark_app` sum of his two graphs (196.8 ms here), against 197.3 ms for ours; see
[Gap to Chon-Ming's IR on the same NUC](#gap-to-chon-mings-ir-on-the-same-nuc-2026-12-11). On the B70, the
same build with IRs re-exported with the fix gives INT8 sym **67.1 ms** (from 71.8 ms on the old patches) and
INT8 asym **69.6 ms** (from 75.1 ms). That INT8 sym configuration scores **73.25 %** on the full RoboCasa
protocol (879/1,200), against 72.75 % on the old patches and upstream's 73.1 % `compile`; see
[INT8 sym on the `c9a0929` build](#result-int8-sym-on-the-c9a0929-build-full-protocol-24-tasks--50-episodes).
OV f16 with the same optimized, layout-fix IR on the same build (another B70 host) scores **71.6 %**
(859/1,200). INT8 sym (73.25 %) and INT8 asym (71.75 %) are within 1.7 points of it, and no gap is
significant: INT8 costs no measurable closed-loop accuracy on RoboCasa. The weak stove and microwave
pick-and-place tasks are just as weak in f16, so they come from the checkpoint, not from INT8; see
[f16 on the `c9a0929` build](#result-f16-on-the-c9a0929-build-full-protocol-24-tasks--50-episodes).
Our own torch bf16 `compile` run (upstream `eval_robocasa.sh`, A100, same 1,200 scenes) scores **70.83 %**
(850/1,200), below all four OV runs (71.6 % to 73.25 %) and 2.3 points below upstream's 73.1 %; no gap is
significant. As on GR-1, OV f16 and INT8 match torch bf16 on the same scenes; see
[torch bf16 `compile`](#result-torch-bf16-compile-full-protocol-24-tasks--50-episodes).

GR-1 Tabletop (`RLDX-1.1-FT-GR1`, full upstream protocol, 1,200 episodes): INT8 asym (second B70 machine)
scores **58.75 %**, OV f16 (this machine) **57.4 %** and our own torch bf16 `compile` run (upstream
`eval_gr1.sh`, A100) **58.5 %**, against upstream's reported 60.3 %. All three are within 1.4 points of each
other and none of the gaps is significant (torch vs f16 p ≈ 0.6, torch vs INT8 p ≈ 0.9, torch vs upstream
p ≈ 0.36): OV f16 and INT8 match torch bf16 on the same scenes.

## Setup

The checkpoint row is for the LIBERO runs; RoboCasa and GR-1 have their own sections.

| Item | Value |
|---|---|
| Checkpoint | `RLWRLD/RLDX-1.1-FT-LIBERO-IMG` (2 cameras × 1 frame, 256², text bucket 64) |
| Device | Intel Arc Pro B70 (`GPU.0`). `GPU.1` is the RTX 3090 through OpenCL; do not use it |
| Second device | Arc B390 iGPU of an ASUS NUC (Core Ultra X7 358H, 32 GB LPDDR5 shared), latency only |
| Host | i9-10980XE, 125 GB RAM; RTX 3090 used for torch references |
| Software | OpenVINO 2026.4.1 (pip), or the source build `2abe4c9` with Chon-Ming's plugin patches where a row says "+ OV plugin patches", or `2027.0.0-24246-c9a09296d2a` (`c9a0929` + Chon-Ming's 9 patches) where a row says so; NNCF 3.4.0; RLDX-1 `v1.1.0` + the export code on `dev-1.1-chon-ming`. Since 2026-12-20 the export scripts require OpenVINO 2027.0.0 or newer, built as described in [Running latency and parity on a new machine](#running-latency-and-parity-on-a-new-machine) |
| Export | fp32 CPU trace → IR with FP16 weights, static shapes, batch 1 |

### LIBERO pipeline

```bash
cd ~/git/RLDX-1
S=run_scripts/export/rldx_openvino.py
# 1. Export (f16-safe action head, SwiGLU/vision-MLP widths padded to 64)
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-LIBERO-IMG --hidden-alignment 64 \
    --output /tmp/rldx11_libero_img_ov_a64
# 2. INT8 weight compression (data-free, per-channel symmetric)
.venv/bin/python $S quantize --export-dir /tmp/rldx11_libero_img_ov_a64 \
    --output /tmp/rldx11_libero_img_ov_a64_int8 --mode int8_sym
# 3. Latency (blank observation; shapes are static, so input content does not change timing)
.venv/bin/python $S bench  --backend openvino --export-dir <dir> --ov-device GPU.0 --ov-precision f16 \
    --iters 50
# 4. Parity fixtures: record real observations from a torch server while a LIBERO eval drives it
#    (every 10th request, up to 64), then compare
.venv/bin/python $S serve --model-path RLWRLD/RLDX-1.1-FT-LIBERO-IMG --runtime-profile eager \
    --record-dir fixtures/libero --port 20000
.venv/bin/python $S parity --export-dir <dir> --fixtures fixtures/libero \
    --ov-devices GPU.0 --ref-device cpu --ref-dtype fp32
# 5. Closed loop (upstream eval_libero.sh untouched; batch-1 export -> N_ENVS=1)
N_EPISODES=10 bash run_scripts/export/eval_libero_openvino.sh rldx11_ov_int8 \
    /tmp/rldx11_libero_img_ov_a64_int8 GPU.0
```

The LIBERO IRs above were written to `/tmp` and no longer exist; write new ones to `exports/`. Exporting on
`dev-1.1-chon-ming` now also applies the 1/64 VL-row rescale and the export optimizations, so a re-export
is not the IR measured in the LIBERO sections.

### Running latency and parity on a new machine

These steps were checked on a fresh clone of `dev-1.1` without flash-attn, before the export
optimizations. On the B70, `bench` gave 89.0 ms for INT8 asym and `parity` reproduced the numbers in
[RoboCasa readiness](#robocasa-readiness-export-and-open-loop-precision-rldx-11-ft-robocasa)
(max 6.64e-2, mean 9.2e-4, cos 0.99919). With `dev-1.1-chon-ming`, step 5 builds the optimized graph: expect
the `_a64_opt` numbers of
[RoboCasa export optimizations](#robocasa-export-optimizations-from-chon-ming-2026-12-01) instead (INT8 asym
about 79 ms, parity max 9.95e-2). Copied `exports/rldx11_robocasa_ov_a64*` IRs are the unoptimized ones.
Those checks used pip OpenVINO 2026.4.1. Since 2026-12-20 `rldx_openvino.py` and the eval runners refuse
anything older than 2027.0.0, so step 2 builds OpenVINO from the patch series in Chon-Ming's repository
([intel-sandbox/RLWRLD-RLDX-1.1-ROBOCASA](https://github.com/intel-sandbox/RLWRLD-RLDX-1.1-ROBOCASA/tree/main),
`openvino_library/BUILD.md` and `patches/ov/SERIES.md`) as a wheel for the model venv. That build step has
not been re-run end to end on a fresh machine; it is the recipe of the wheel in this machine's venv.

Requirements: Linux x86_64 with `git` and [`uv`](https://docs.astral.sh/uv/), an Intel GPU with its
compute runtime (driver) installed, and a user that can open `/dev/dri/renderD*` (usually the `render`
group). No CUDA is needed. Building OpenVINO also needs `cmake` and a C++17 compiler. Disk: venv 6.5 GB,
checkpoint 13 GB, and 12 GB (f16) or 5.7 GB (INT8) per IR.

```bash
# 1. Code: the fork's dev-1.1-chon-ming branch (upstream v1.1.0 lacks run_scripts/export and the export patches)
git clone -b dev-1.1-chon-ming git@github.com:eugene123tw/RLDX-1.git ~/git/RLDX-1
cd ~/git/RLDX-1

# 2. Model venv. flash-attn needs CUDA to build and the export script runs PyTorch SDPA, so skip it
uv sync --python 3.10 --no-install-package flash-attn
# OpenVINO 2027.0.0: base c9a09296d2a13e + Chon-Ming's patch series (8 OpenVINO patches, 1 oneDNN patch),
# built as a wheel for this venv's Python 3.10. Pins and patch list: openvino_library/BUILD.md in his repo
git clone https://github.com/intel-sandbox/RLWRLD-RLDX-1.1-ROBOCASA.git ~/git/RLWRLD-RLDX-1.1-ROBOCASA
P=~/git/RLWRLD-RLDX-1.1-ROBOCASA/patches/ov
git clone https://github.com/openvinotoolkit/openvino.git ~/openvino-c9a0 && cd ~/openvino-c9a0
git checkout c9a09296d2a13e && git submodule update --init --recursive
(cd src/plugins/intel_gpu/thirdparty/onednn_gpu && git checkout ea401d0eac9f && git apply "$P"/0001-onednn.patch)
for p in "$P"/0001-GPU-*.patch "$P"/000{2,3,4,5,6,7,9}-*.patch; do
  git apply --check "$p" && git apply "$p" && echo "applied $(basename "$p")" || break
done
uv pip install --python ~/git/RLDX-1/.venv/bin/python -r src/bindings/python/wheel/requirements-dev.txt
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_GPU=ON -DENABLE_PYTHON=ON -DENABLE_WHEEL=ON \
    -DENABLE_TESTS=OFF -DPython3_EXECUTABLE=$HOME/git/RLDX-1/.venv/bin/python
cmake --build build -j"$(nproc)"
cd ~/git/RLDX-1
# openvino/nncf are not in uv.lock: reinstall them after every later `uv sync` or `uv run`
uv pip install --python .venv/bin/python ~/openvino-c9a0/build/wheels/openvino-2027.0.0-*-cp310-*.whl nncf==3.4.0
.venv/bin/python -c "import openvino as ov; print(ov.get_version())"   # 2027.0.0-<build>-c9a09296d2a

# 3. The Intel GPU must be listed (e.g. ['CPU', 'GPU.0']); use its name for --ov-device below
.venv/bin/python -c "import openvino as ov; print(ov.Core().available_devices)"

# 4. Checkpoint (public, 13 GB, into ~/.cache/huggingface). bench and parity need it even for
#    OpenVINO runs: config, processor and normalization stats are read from it
.venv/bin/hf download RLWRLD/RLDX-1.1-FT-ROBOCASA

# 5. Exports: copy them from a machine that has them ...
rsync -a <host>:~/git/RLDX-1/exports/ exports/
#    ... or build them here (CPU only, about 30 GB RAM, about 25 min for the f16 export)
S=run_scripts/export/rldx_openvino.py
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-ROBOCASA \
    --hidden-alignment 64 --output exports/rldx11_robocasa_ov_a64
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a64 \
    --output exports/rldx11_robocasa_ov_a64_int8 --mode int8_sym
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a64 \
    --output exports/rldx11_robocasa_ov_a64_int8asym --mode int8_asym

# 6. Parity fixtures and fp32 reference cache (76 MB); recording them needs CUDA and the simulator
rsync -a <host>:~/git/RLDX-1/fixtures/ fixtures/

# 7. Latency (no fixtures needed)
mkdir -p results/ov_bench
for d in rldx11_robocasa_ov_a64 rldx11_robocasa_ov_a64_int8 rldx11_robocasa_ov_a64_int8asym; do
  .venv/bin/python $S bench --backend openvino --export-dir exports/$d --ov-device GPU.0 \
      --ov-precision f16 --iters 50 --report results/ov_bench/robocasa_bench_$d.json
done

# 8. Parity against the cached fp32 reference; INT8 exits 1 because it misses the 5e-2 bar
for d in rldx11_robocasa_ov_a64 rldx11_robocasa_ov_a64_int8asym; do
  .venv/bin/python $S parity --export-dir exports/$d --fixtures fixtures/robocasa \
      --ref-device cpu --ref-dtype fp32 --ref-cache fixtures/rldx11_robocasa_ref_fp32.npz \
      --ov-devices GPU.0 --report results/ov_bench/robocasa_parity_$d.json
done
```

Compare the parity output with the table in
[RoboCasa readiness](#robocasa-readiness-export-and-open-loop-precision-rldx-11-ft-robocasa).
`--torch-candidates` is left out because it needs CUDA; its calibration rows (torch bf16 and `any:fp8`)
are already in that table.

### RoboCasa closed loop on a fresh machine

`run_scripts/export/eval_robocasa_openvino.sh` does not install anything. It checks the prerequisites
first and stops with the missing step:

1. **Repo, model venv, Intel GPU:** steps 1 to 3 of
   [Running latency and parity on a new machine](#running-latency-and-parity-on-a-new-machine).
   On a machine with CUDA, plain `uv sync --python 3.10` also works and installs flash-attn.
2. **Simulator:** `INSTALL_FLASH_ATTN=0 bash run_scripts/eval/robocasa_kitchen/setup_robocasa.sh`.
   It initializes the submodule, builds the venv with robosuite 1.5.1 and downloads about 5 GB of
   kitchen assets.
3. **Exports:** run `export` without `--observation`, then `quantize --mode int8_asym`; the commands
   are in the script header. This needs only the CPU, about 30 GB of RAM and about 25 min, and it
   downloads the checkpoint. No CUDA or recorded observations are needed: a blank observation gives
   the same input layout as a recorded RoboCasa one (checked against the existing export). Recorded
   fixtures are needed only for `parity`. Copying an existing export directory also works.

Disk needed: about 40 GB (checkpoint 13 GB, f16 IR 12 GB, INT8 IR 5.7 GB, assets and venv about 10 GB).

### GR-1 closed loop on a fresh machine

`run_scripts/export/eval_gr1_openvino.sh` also installs nothing and stops with the missing step:

1. **Repo, model venv, Intel GPU:** steps 1 to 3 of
   [Running latency and parity on a new machine](#running-latency-and-parity-on-a-new-machine).
2. **Simulator:** `INSTALL_FLASH_ATTN=0 bash run_scripts/eval/gr1_tabletop/setup_gr1.sh`. It checks out
   the `robocasa-gr1-tabletop-tasks` submodule, applies the determinism and reset-settle patches, builds
   the venv with robosuite 1.5.1 and downloads the tabletop assets. The patches edit the submodule, so
   `git pull` does not bring them.
3. **Checkpoint:** `.venv/bin/hf download RLWRLD/RLDX-1.1-FT-GR1`. The GR-1 README warns that
   `max_num_embodiments` in `config.json` can disagree with the weights; check the first dimension of
   `action_model.action_decoder.layer1.W` before exporting.
4. **Exports:** `export` with the new rescale, then `quantize --mode int8_sym` and `--mode int8_asym`
   (commands in the **Steps** of the [GR-1 section](#gr-1-tabletop-rldx-11-ft-gr1-validation-plan) and in
   the script header). CPU only, about 30 GB of RAM.

## Fixes and improvements

Everything changed to export RLDX-1.1 to OpenVINO, keep it finite in f16 and make it faster: the code
changes on the branch, upstream's f16 overflow fix and the RoboCasa export optimizations with their
measurements. Chon-Ming's OpenVINO plugin patches are measured in the last subsection but live in OpenVINO,
not in RLDX-1.

### OpenVINO changes in `dev-1.1-chon-ming` vs `main`

`git diff main...dev-1.1-chon-ming`: 16 files, of which 9 are model/planner source, 4 are export and
eval scripts, and the rest are reports and `.gitattributes`. The model changes are all exact in fp32 (or
exact up to the VL-row norm eps). Unless a row says "export only", the change is also live in eager torch
and gives the same results there. Every export-only change is applied by `rldx_openvino.py export` and
recorded in `rldx_openvino.json`. The changes fall into four groups, referred to by number in the rest of
the report.

**Group 1: export entry point (new code).**

| Change | Where | What it does |
|---|---|---|
| `RLDXExport`, `layout_signature`, `graph_inputs` | `rldx/model/export.py` (new) | Wraps the upstream eager `RLDX.get_action` for one planned input layout, so the model is not re-implemented. Non-empty tensor leaves become named graph inputs; host layout, plan sizes and empty tensors are baked in. Noise is a graph input, so parity runs can share it with torch. A request whose layout differs from the exported one (text bucket, resolution, batch) is rejected. |
| Tensor-image path in the graph | `rldx/model/export.py` | Raw `uint8` frames are normalized and patchified inside the IR (`TensorImageSpec.pixel_values`), so the host does no image preprocessing. |
| `rldx_openvino.py` | `run_scripts/export/` (new) | `export` (fp32 CPU trace → IR with FP16 weights, static shapes, named inputs/outputs), `quantize` (NNCF data-free weight compression: `int8_sym`, `int8_asym`, `int4_*`, `--ignore`), `parity`, `bench`, `serve` (upstream policy server on torch or an IR; `--record-dir` records fixtures), `--ov-config KEY=VALUE`. |
| Closed-loop runners | `run_scripts/export/eval_{libero,robocasa,gr1}_openvino.sh` (new) | Upstream eval protocols against the OV server, upstream launchers untouched. |

**Group 2: changes needed to convert at all** (commit `e26ee29`). Without them `ov.convert_model` fails, or the
graph does not compile on the GPU.

| Change | Where | Why |
|---|---|---|
| Local correlation gathered with plain indexing instead of `torch.diagonal` + pad + stack | `motion.py` (`STSSTransformation`) | OpenVINO has no `aten::diagonal` conversion rule. [#39529](https://github.com/openvinotoolkit/openvino/pull/39529) adds one; still open on 2026-12-18. |
| Patchify split into two permutes, rank ≤ 8 | `tensor_image.py` | The previous single rank-10 permute exceeds the GPU plugin's rank limit. Output order is unchanged. |
| RoPE ids: zero-length slice writes | `msat.py` (`_position_ids`) | **Dropped 2026-12-20; upstream code again.** Without physics tokens the last two writes are empty, and OpenVINO 2026.4.1 crashes (SIGFPE) constant-folding the zero-size `Broadcast` inside `convert_model`, with TorchScript tracing and `torch.export` alike. Fixed in 2026.5.0 by [#38353](https://github.com/openvinotoolkit/openvino/pull/38353); the `c9a0929` build converts the unguarded code (`physical-ai-studio/tmp_scripts/zero_len_slice_repro.py`). The guards were removed once the scripts started requiring OpenVINO 2027.0.0; a full RoboCasa export without them on the `c9a0929` build converts, and OV GPU.0 f32 vs torch fp32 is 1.1e-3 as before. |
| `.mT` → `.transpose(-1, -2)` | `qwen3vl_execution.py` | No `aten::mT` conversion rule in 2026.4.1. [#38789](https://github.com/openvinotoolkit/openvino/pull/38789) (merged) adds one: the `c9a0929` build converts `.mT` with both TorchScript tracing and `torch.export`, with the correct output on CPU. The rewrite can go once RLDX-1 requires an OpenVINO release that has it. |
| `original_inv_freq` gets its own storage (`clone()`) | `modeling_qwen3_vl.py` | Two buffers that alias one tensor break the tracer. |
| Skip `create_causal_mask` when `text_attention` is planned | `modeling_qwen3_vl.py` | That mask is never used on the planned path, and its transformers vmap code does not trace. |
| Empty tensors are not graph inputs | `export.py` (`_is_input`) | Constant folding crashes on empty inputs. |

**Group 3: f16 correctness on the GPU.**

| Change | Where | Why |
|---|---|---|
| VL-row rescale: `MSAT.rescale_vl_rows(s)` scales `vl_proj_to_sa`, and `SingleStreamBlock(row_scale=...)` scales the cognition rows of each residual update by s (default 1/64, `--vl-row-scale`). Export only. | `msat.py`, `blocks.py` (commit `8a6fde9`, replaces the earlier 1/16 whole-stream rescale from `e26ee29`) | The cognition rows of the MSAT single-stream residual peak at 6e4 to 3.85e5, above the f16 max of 65,504. Exact apart from the norm eps on those rows. See [f16 overflow: upstream's fix](#f16-overflow-upstreams-fix). |
| First denoising step gets its own copy of every double block's `vl_mlp.w3` (`untie_first_denoising_step`). Export only. | `export.py` | Works around an OV GPU f16 bug on weights shared by the unrolled denoising steps (physical-ai-studio#1428). Identical constants are stored once, so the IR does not grow. |
| Both are on by default (`--no-f16-safe` turns them off). The export checks fp32 exactness against `--rescale-tol` and prints the activation peaks before and after. | `rldx_openvino.py` | |

**Group 4: latency** (commit `90069e3`, 2026-12-01, ported from Chon-Ming's workspace; see
[RoboCasa export optimizations from Chon-Ming](#robocasa-export-optimizations-from-chon-ming-2026-12-01)).

| Change | Where | Effect on the IR / GPU |
|---|---|---|
| `masked_scatter_rows`: each selected row is gathered by its rank (`cumsum` in int64) instead of compacting the mask. Used for the image-embedding scatter and the layer-4 motion-slot insert. | `layer_wrapper.py`, `adapter.py` | Static shapes, no `NonZero` (2 → 0 nodes, -4.5 ms on the B70 f16 IR). |
| Batched vision attention: when all images have the same length, one direct 4D `F.scaled_dot_product_attention` call instead of one call per image through the transformers wrapper. | `modeling_qwen3_vl.py` (`Qwen3VLVisionAttention`) | Vision SDPA 324 → 27 nodes, all fused (the wrapper traced to 5D, which the GPU plugin decomposes). Falls back to the per-image loop for mixed sizes. |
| Batched vision attention layout (2026-12-11, commit `88578f2`): q/k/v go from the token-major `[S, H, D]` RoPE output to `[images, H, chunk, D]` with one reshape + transpose, instead of transpose, reshape, transpose. | `modeling_qwen3_vl.py` (`Qwen3VLVisionAttention`) | The single permute folds into SDPA; the old sequence left 81 `permute_ref` kernels (3 per block). Transpose 14.5 → 1.7 ms, B390 INT8 sym 214.1 → 200.1 ms. Bit-exact in torch. See [Gap to Chon-Ming's IR](#gap-to-chon-mings-ir-on-the-same-nuc-2026-12-11). |
| `split_qkv()`: three exact q/k/v `Linear`s instead of one `qkv` plus reshape/permute/unbind. Export only (`--no-split-vision-qkv` to skip). | `modeling_qwen3_vl.py`, `rldx_openvino.py` | Crop + Split 3.5 → 0.3 ms on the B70 (14.5 → 1.1 ms on the B390). +54 MatMuls. |
| Text attention: additive float mask instead of a boolean one, and KV heads expanded with `repeat_interleave` instead of `enable_gqa=True`. | `qwen3vl_execution.py` (`_sdpa_attend`) | The 18 text SDPAs become 4D with a float mask, so the GPU runs them fused. They had never been fused, not even in the original IR. |
| `--hidden-alignment` (64 or 128): zero-pads the SwiGLU / vision-MLP widths, using the padding upstream already applies for its `any:*` presets. Export flag only, no model change. | `rldx_openvino.py` | Avoids the slow INT8 GEMM fallback for K = 10,922 (`w3` 1.35 ms per call). 64 is enough; 128 adds about 1 % in INT8. |

Net effect of group 4 on RoboCasa, stock OpenVINO 2026.4.1: SDPA 390 → 93 nodes (all fused), ops
17,411 → 16,449, Transposes 770 → 558. Latency on the B70: f16 107.3 → 97.4 ms (-9 %), INT8 asym 89.7 →
78.3 ms (-13 %). On the B390: f16 -6.7 %, INT8 sym and asym -11 %. Open-loop parity is unchanged within
noise.

**Not in this branch.** Chon-Ming's OpenVINO plugin patches (ScatterElementsUpdate, Xe3 SDPA tiles,
DynamicQuantize fusion, oneDNN) live in the OpenVINO source build `2abe4c9`, not in RLDX-1. The same IRs
run on that build give a further -4 % (B70) to -8 % (B390) for INT8 asym. His IR rewrites were not ported:
they match node names, width 1152 and bf16 constants, so they do not apply to our f16 IR.

**Upstream OpenVINO and oneDNN PRs** (status checked on GitHub on 2026-12-18). These PRs put our group 2 and
group 4 changes and the plugin patches into OpenVINO and oneDNN, so that stock OpenVINO handles the unpatched
RLDX-1 graph. Of the 14 PRs, 6 are merged, 6 are open and 2 are closed.

| Our change | PR | Status | What the PR does | Does it replace ours? |
|---|---|---|---|---|
| `.mT` → `.transpose` (group 2) | [#38789](https://github.com/openvinotoolkit/openvino/pull/38789) [PyTorch FE] | merged | Adds an `aten::mT` conversion rule (part of a keypoint-detector coverage PR) | Yes, from the next OpenVINO release. Checked on the `c9a0929` build: `.mT` converts with tracing and `torch.export`, correct output on CPU. 2026.4.1 still needs the rewrite. |
| Zero-length slice guards in `_position_ids` (group 2) | [#38353](https://github.com/openvinotoolkit/openvino/pull/38353) [Core] | merged, in 2026.5.0 | Zero-size output in the reference `Broadcast`, so constant folding no longer divides by zero | Yes, from 2026.5.0; dropped from RLDX-1 on 2026-12-20. Checked 2026-12-20: unguarded upstream code crashes conversion on 2026.4.1 (minimal case and real MSAT, trace and `torch.export`), and converts on CPU and GPU on the `c9a0929` build. It was not one of ours; Chon-Ming's workspace never needed the guard because it exports with master builds that contain it. |
| `torch.diagonal` → plain indexing (group 2) | [#39529](https://github.com/openvinotoolkit/openvino/pull/39529) [PyTorch FE] | open, no approval | Adds an `aten::diagonal` converter (transpose/reshape + one `Gather`), for TorchScript, `torch.export` and `torch.compile` | Yes once merged. Until then the rewrite in `motion.py` stays. |
| `masked_scatter_rows` (group 4) | [#40616](https://github.com/openvinotoolkit/openvino/pull/40616) [PyTorch FE] | open | Converts a row-mask `masked_scatter` to static `CumSum` + `Gather`, no `NonZero`; also adds a blocked integer `CumSum` on GPU | Yes, at conversion time. Check that its `CumSum` runs in int32/int64: on bool, OV keeps 8 bits and wraps at 256 rows. |
| Batched vision attention (group 4) | [#40844](https://github.com/openvinotoolkit/openvino/pull/40844) [Transformations] `SplitSDPAConcatFusion` | open, approved | Merges `Split(Q,K,V) → N × SDPA → Concat` into one SDPA with the chunks as the batch; skips unequal splits and dynamic shapes | Yes for equal-size images (RoboCasa: 12 × 256 tokens). The merged SDPA must stay 4D with a non-boolean mask, or the GPU decomposes it. |
| `split_qkv()` (group 4) | [#40799](https://github.com/openvinotoolkit/openvino/pull/40799) [GPU] split an FC whose output is unbound | open, no reviews | Splits `FC → Reshape → [Transpose] → P × Gather` into P FCs, removing the wide output and the Gathers | INT8 IRs only: the weight must be a byte-wide constant, so the f16 IR still needs `split_qkv()`. The vision qkv passes the geometry and traffic gates (P = 3, part 1152, about 42 MB saved vs 14 MB added). |
| Text attention: boolean mask → additive (group 4) | [#40605](https://github.com/openvinotoolkit/openvino/pull/40605) [GPU] keep SDPA fused when the mask is boolean | merged 2026-12-18 | Rewrites a boolean mask to `Select(mask, 0, -inf)` before `CommonOptimizations`, so SDPA stays fused | The mask half only. Our trace with `enable_gqa=True` is 5D, which stays unfused even with a float mask, so the `repeat_interleave` KV expansion is still needed. PR: 226.4 → 216.5 ms on a graph with 45 SDPAs, 18 with boolean masks (the RLDX backbone: 27 vision + 18 text). |
| `--hidden-alignment` (group 4) | [#40660](https://github.com/openvinotoolkit/openvino/pull/40660) [GPU] K-aligned dynamic-quantization group size | closed | An unset group size would have become the largest of 128 / 64 / 32 that divides K | No. The author closed it (better on the B390, worse on the B580) in favour of padding at IR export, so `--hidden-alignment` stays. |
| Plugin patch 1: ScatterElementsUpdate | [#40578](https://github.com/openvinotoolkit/openvino/pull/40578) [GPU] atomic-free row-reduce kernel | open | Destination-driven reduction kernel when the indices are a Broadcast/Tile of one index per row | Yes if our 3 nodes pass its gate (fp16, static, axis 0). PR: 1.76 → 0.07 ms per node, 3 nodes per call, whole model 109.0 → 99.7 ms. Ours: 3.2 ms on the B70, 3 × 3.6 ms on the B390. |
| Plugin patch 2: Xe3 SDPA tiles | [#40538](https://github.com/openvinotoolkit/openvino/pull/40538) [GPU] smaller SDPA micro-kernel tiles for iGPUs | closed | Smaller prefill tiles for head sizes 65 to 128 | Closed 2026-12-08: `sdpa_micro` was replaced by `sdpa_ocl` ([#38441](https://github.com/openvinotoolkit/openvino/pull/38441)). Re-measure the B390 on a build with #38441 before porting the tiles again. |
| Plugin patches 3, 4: DynamicQuantize fusion into MVN / RMS | [#40592](https://github.com/openvinotoolkit/openvino/pull/40592) [GPU] | merged | The norm kernel writes the int8 activations and scales itself, so the separate `dynamic_quantize` node goes away (symmetric int8, group ≥ 32) | Yes for the INT8 IRs. PR: about -3.5 % on RLDX-1.1 RoboCasa. Targets the 421 DynamicQuantize kernels (15.9 ms) in the B390 profile. |
| dec-9 patch 0007 | [#40854](https://github.com/openvinotoolkit/openvino/pull/40854) [GPU] DynamicQuantize fusion into SwiGLU | open | Same fusion, for `swiglu_gpu_opt` | Applies where the plugin forms a SwiGLU op ahead of an INT8 FC (MLP down projections). Not measured on its own. |
| Plugin patch 5 (INT8 GEMM, oneDNN) | [oneDNN #6754](https://github.com/uxlfoundation/oneDNN/pull/6754) Xe3 int8 GEMM catalog entries | merged in oneDNN `main` | Three Xe3 `kernel.db` entries, size-restricted to the RLDX-1.1 backbone MLP matmuls (s8 activations with per-token group-128 scales, s8 weights with per-OC scales) | Yes on Xe3 (B390), once OpenVINO's oneDNN submodule is bumped past it. PR: 1.10–1.16× per GEMM. |
| — | [#39594](https://github.com/openvinotoolkit/openvino/pull/39594) [GPU] constant subgraphs in `propagate_constants` | merged | Runs constant subgraphs one connected group at a time with the main program's kernels, so a weight and its reordered copy are not all alive at once | No RLDX change involved. Lowers peak memory while compiling large IRs, which matters for the 12 GB f16 IR on the B390's shared memory. Not measured on RLDX. |

Even with all of these merged, RLDX-1 keeps groups 1 and 3 and most of group 2: the conversion fixes (all but
`.mT` and the zero-length slice guards, and `torch.diagonal` until #39529 merges), the VL-row rescale and the first-step untie
(physical-ai-studio#1428). It also keeps `--hidden-alignment` (#40660 was closed), the KV expansion for the text
GQA and, for the f16 IR, `split_qkv()`.

### f16 overflow: upstream's fix

RLWRLD confirmed the overflow is expected on every released RLDX-1.1 checkpoint and located it. It
is not in the state and action tokens. The MSAT single-stream blocks run one sequence of 64 cognition
tokens followed by the time, state and action tokens. The cognition tokens enter through
`action_model.model.vl_proj_to_sa`, and a few of its output channels (channel 42 is the largest) have
large weights. Only the cognition rows exceed the f16 range. The state and action rows stay below
about 2k. Upstream's fp32 peaks on synthetic inputs: RoboCasa 58k to 66k, LIBERO about 84k, GR-1 up
to 385k. Ours (73k to 111k) are in line.

The output reads only the state and action rows, and the cognition rows reach them only through each
block's pre-norm, a LayerNorm without affine parameters. So the cognition rows can live at a smaller
scale. The export (`rldx_openvino.py export`, `--vl-row-scale`, default 1/64) now does:

1. Multiply the weight and bias of `vl_proj_to_sa` by s = 1/64 (`MSAT.rescale_vl_rows`).
2. In each of the 8 single-stream blocks, scale the residual update per row before the add:
   `x = x + r * F(LN(x))`, with r = s for the 64 cognition rows and 1 for the rest
   (`SingleStreamBlock(row_scale=...)`).

The only change in exact arithmetic is the norm eps on the cognition rows (effectively eps / s²).
Upstream's numbers: fp32 relative difference at most 1.6e-6; GR-1 peak 385k down to about 6k; f16 vs
fp32 0.08 % to 0.11 % relative L2 (their bf16 path: 0.7 % to 1.0 %). Our synthetic check of the code
(cognition rows pushed to 162k): fp32 relative difference 2e-7, the original gives non-finite f16
outputs, the rescaled one 7e-4 relative L2. The state and action rows are untouched.

Compared with the 1/16 rescale of the earlier IRs (see [Precision](#precision)): 1/16 would leave GR-1
at about 24k. The new
recipe also touches one layer's weights instead of every writer to the stream, and leaves the double
blocks alone. The export prints the single-stream peaks split into cognition rows
(`<msat.single.vl_rows>`) and state/action rows (`<msat.single.sa_rows>`), before and after the
rescale, and warns if anything is still above the f16 limit.

Upstream also asked that the backbone `LayerNorm` / `RMSNorm` variance stays in fp32: the residual
stream peaks around 12k, which fits f16, but its square does not. The OV GPU plugin already does this.
On the RoboCasa f16 IR every norm compiles to a fused `rms` (197) or `MVN` (156) kernel, and a
stand-alone test at 12k magnitude stays finite with about 4e-4 relative L2 error.

### RoboCasa export optimizations from Chon-Ming (2026-12-01)

**Source.** The optimizations in this section are Chon-Ming's; we ported them into RLDX-1 and measured them.
They come from his OpenVINO workspace for the same checkpoint, shared with us as
`RLWRLD-RLDX-1.1-ROBOCASA-main` (pinned to RLDX-1 `v1.1.0` like our `dev-1.1`; "RLWRLD" in the repo name is
the model's publisher, not the author of the optimizations). It exports two bf16 graphs
(`backbone`, `denoise`) with `torch.export`, applies its fixes as runtime monkey-patches and IR rewrites, and
measures on an Arc B580 (README) and on iGPUs (B390 / ptl-test). Upstream RLDX-1 itself has no commits after
`v1.1.0`, so there was nothing to merge; the changes were ported into the RLDX-1 source instead (commit
`90069e3` on `dev-1.1-chon-ming`). Their IR
rewrites match node names, a fixed width (1152) and bf16 constants, so they do not apply to our f16 IR.
Their OpenVINO plugin patches (`patches/ov/`) are applied only in the B390 and B70 "+ OV plugin patches"
rows (source build `2abe4c9`); everything else below is stock pip OpenVINO 2026.4.1.

| Chon-Ming's workspace | Ours | Where |
|---|---|---|
| Export patches 2, 4, 5, 6a (needed to convert) | already in `dev-1.1`, or not needed by our `ov.convert_model` trace | — |
| Export patch 1: `masked_scatter` → static `index_copy` | `masked_scatter_rows`: gathers each selected row by its rank, no `NonZero`; used for the image scatter and the layer-4 motion-slot insert | `layer_wrapper.py`, `adapter.py` |
| Export patch 3: one batched SDPA over the 12 images | batched attention when all images have the same length, called as a direct 4D `F.scaled_dot_product_attention` | `modeling_qwen3_vl.py` |
| IR Fix 1 + 2: fold the qkv split into the MatMul | `Qwen3VLVisionAttention.split_qkv()`: three exact q/k/v projections, applied by `export` (`--no-split-vision-qkv` to skip) | `modeling_qwen3_vl.py`, `rldx_openvino.py` |
| IR Fix 4: boolean SDPA masks → additive | additive float mask in the text attention, and KV heads expanded instead of `enable_gqa` | `qwen3vl_execution.py` |
| K-pad every MLP K to 128 | `--hidden-alignment 128` (we already exported with 64) | `export` flag |
| OV plugin patches (ScatterElementsUpdate, Xe3 SDPA tiles, DynamicQuantize fusion, oneDNN) | B390 and B70: OpenVINO source build `2abe4c9` with the patches, same IRs (no re-export) | build tree via `PYTHONPATH` / `LD_LIBRARY_PATH` |

Every change is exact in fp32: q/k/v split 0.0, batched vs per-image attention 0.0, static scatter
`torch.equal`, OV CPU f32 vs torch fp32 still 1.1e-3. The scatter and attention changes also run in eager
torch (same results); only the q/k/v split is export-only.

**What OpenVINO GPU needs to fuse attention.** The first build of these changes was about 3 % *slower*
(f16 110.5 ms, INT8 asym 91.3 ms). Per-op profiling showed no fused SDPA kernel at all: every attention had
been decomposed into MatMul + Softmax + Transpose. Stand-alone tests on the B70 pin down the rule: the GPU
plugin keeps `ScaledDotProductAttention` as its fused kernel only for **4D** inputs with a **non-boolean**
mask.

| SDPA in the IR | Fused on GPU? |
|---|---|
| MSAT `[1,24,82,64]`, no mask | yes |
| vision batched, 4D `[12,16,256,72]` | yes |
| vision batched, 5D `[12,16,1,256,72]` (traced through the transformers SDPA wrapper) | no |
| text, 5D GQA `[1,8,4,303,128]`, boolean mask (`enable_gqa=True`; also in the old IR) | no |
| text, 5D GQA, float mask | no |

So the text attention had never run fused, even in the original IR. Calling SDPA directly for the batched
vision path and expanding KV heads (`repeat_interleave`) for the text path makes all 93 attentions 4D with a
float mask, and all of them fused.

**Graph** (RoboCasa, batch 1, both alignments give the same counts):

| | `_a64` (before) | `_a64_opt` / `_a128_opt` |
|---|---|---|
| Ops | 17,411 | 16,449 |
| `ScaledDotProductAttention` | 390 (324 vision, 18 text, 48 MSAT) | 93 (27, 18, 48) |
| `NonZero` (dynamic output shape) | 2 | 0 |
| `Transpose` | 770 | 558 |
| `MatMul` | 454 | 508 (+54 from the q/k/v split) |

**GPU profile** (`PERF_COUNT`, f16, device time per call, top op types;
`physical-ai-studio/tmp_scripts/rldx11_ov_profile_ops.py`):

| Op type | `_a64` | `_a64_opt` |
|---|---|---|
| FullyConnected | 64.5 ms | 65.3 ms |
| SDPA (fused) | 3.9 ms | 6.0 ms (now includes the text layers) |
| Transpose | 4.8 ms | 4.0 ms |
| NonZero | 4.5 ms | — |
| MatMul (unfused attention) | 3.6 ms | — |
| ScatterElementsUpdate | 3.2 ms | 3.2 ms (target of Chon-Ming's plugin patch 1) |
| Crop + Split (qkv split, per-image loop) | 3.5 ms | 0.3 ms |
| **Total device time** | **100.5 ms** | **90.1 ms** |

**Latency**, B70 `bench` (median `get_action`, 2 × 50 calls after 10 warm-up, recorded fixture `000000`):

| IR | get_action | model | vs before |
|---|---|---|---|
| f16 `_a64` (before) | 107.3 ms | 105.8 ms | |
| f16 `_a64_opt` | **97.4 ms** | 95.9 ms | -9.2 % |
| f16 `_a128_opt` | 97.6 ms | 96.0 ms | -9.0 % |
| INT8 asym `_a64_int8asym` (before) | 89.7 ms | 88.2 ms | |
| INT8 asym `_a64_opt_int8asym` | 79.0 ms | 77.5 ms | -11.9 % |
| INT8 asym `_a128_opt_int8asym` | **78.3 ms** | 76.8 ms | -12.7 % |
| INT8 sym `_a128_opt_int8sym`, + OV plugin patches | **71.8 ms** | 70.3 ms | -17.2 % vs 1/16 `_a64_int8` (86.7 ms) |
| INT8 asym `_a128_opt_int8asym`, + OV plugin patches | **75.1 ms** | 73.6 ms | -16.3 % (-4.1 % vs `_a128_opt_int8asym`) |

The two plugin-patch rows (2026-12-03, 2 × 50 calls, repeats 71.7 / 71.9 and 75.1 / 75.1 ms) run the same
IRs on the OpenVINO source build `2abe4c9` with Chon-Ming's plugin patches. The optimized INT8 sym IR has
not been benched on stock OpenVINO on the B70, so its row is compared with the 1/16 sym IR (2026-11-18,
recorded observation). Sym is 3.3 ms faster than asym (B390 with the patches: 8.0 ms).

`--hidden-alignment 128` brings nothing in f16 and about 1 % in INT8: 64 already avoided the slow INT8
fallback, so Chon-Ming's K-pad gain was already in our baseline.

**Open-loop parity**, 32 RoboCasa fixtures vs the cached torch fp32 reference, B70 f16 precision:

| IR | max \|diff\| | mean \|diff\| | min cosine | Bar |
|---|---|---|---|---|
| f16 `_a64` (before, 1/16 IR) | 2.77e-2 | 2.0e-4 | 0.99987 | |
| f16 `_a64_opt` | 2.97e-2 | 2.02e-4 | 0.99985 | f16: PASS |
| f16 `_a128_opt` | 2.87e-2 | 2.04e-4 | 0.99986 | f16: PASS |
| INT8 asym `_a64_int8asym` (before, 1/16 IR) | 6.64e-2 | 9.2e-4 | 0.99919 | |
| INT8 asym `_a64_opt_int8asym` | 9.95e-2 | 8.89e-4 | 0.99871 | `any:fp8`: PASS |
| INT8 asym `_a128_opt_int8asym` | 8.34e-2 | 9.06e-4 | 0.99879 | `any:fp8`: PASS |

f16 is unchanged. INT8 asym has the same mean error but a higher worst case than the earlier 1/16 IR, still
inside upstream `any:fp8` (1.34e-1 / 1.09e-3 / 0.99698). The "before" rows predate the VL-row rescale, so
part of the INT8 max difference may come from the rescale recipe rather than these changes.

**Comparison with Chon-Ming's numbers.** His per-stage breakdown on the B390 iGPU (separate graphs, bf16
and INT8, with and without his plugin patches) is not in the workspace README, which only reports the B580.
Only the two B390 columns compare like for like; the B70 and B580 columns show the same stages on
discrete GPUs.

| Column | Device | Memory | What is timed | OpenVINO |
|---|---|---|---|---|
| Chon-Ming, B390 | Robinson: Panther Lake, Arc B390 iGPU (12 Xe3 cores) | shared, 9600 MT/s (about 154 GB/s if 128-bit) | `backbone` + `denoise` graphs, summed | source build `2abe4c9`; plugin patches in the last stage |
| Ours, B390 | ASUS NUC: Core Ultra X7 358H, Arc B390 iGPU (12 Xe3 cores) | shared, 32 GB LPDDR5, 8533 MT/s, 8 × 16-bit channels (about 137 GB/s) | one graph, `get_action` end to end | pip 2026.4.1; source build `2abe4c9` + plugin patches in the last stage |
| Ours, B70 | Arc Pro B70 dGPU | dedicated | one graph, `get_action` end to end | pip 2026.4.1; source build `2abe4c9` + plugin patches in the last stage |
| Chon-Ming, B580 | `arl`: Arc B580 dGPU (workspace README) | dedicated, 12 GB | `backbone` only | source build `2abe4c9` |

Percentages are against the stock row of the same column.

| Precision | Stage | Chon-Ming, B390 | Ours, B390 | Ours, B70 | Chon-Ming, B580 |
|---|---|---|---|---|---|
| bf16 / f16 | stock | 262 + 96 = 358 ms | 395.1 ms (1/16 IR, 2026-11-18) | 107.3 ms | 121.9 ms |
| | + export optimizations | 230 + 96 = 326 ms (-8.9 %) | **368.7 ms (-6.7 %)** | **97.4 ms (-9.2 %)** | 98.1 ms (-19.5 %) |
| | + OV plugin patches | 215 + 96 = 311 ms (-13.1 %) | **346.1 ms (-12.4 %)** | not measured | not reported |
| INT8 sym | stock | 203.9 + 53.5 = 257.4 ms | 279.0 ms (1/16 IR, 2026-11-18) | 86.7 ms (1/16 IR, 2026-11-18) | — |
| | + export optimizations | 153.8 + 53.5 = 207.3 ms (-19.5 %) | **247.9 ms (-11.1 %)** | not measured | — |
| | + OV plugin patches | 137 + 53.5 = 190.5 ms (-26.0 %) | **224.6 ms (-19.5 %)** | **71.8 ms (-17.2 %)** | — |
| INT8 asym | stock | — | 283.0 ms | 89.7 ms | — |
| | + export optimizations | — | **251.7 ms (-11.1 %)** | **78.3 ms (-12.7 %)** | — |
| | + OV plugin patches | 197.8 ms | **232.6 ms (-17.8 %)** | **75.1 ms (-16.3 %)** | — |

Chon-Ming's backbone alone: bf16 262 → 230 → 215 ms (-12.2 %, then -6.5 %), INT8 sym 203.9 → 153.8 → 137 ms
(-24.6 %, then -10.9 %). Their `denoise` does not change with either stage.

- The f16 gain matches theirs end to end (-9 %). Part of ours comes from the text attention, which never ran
  fused before.
- With the plugin patches, f16 on the B390 gains another -6.1 % (368.7 → 346.1 ms), against -4.6 % for
  Chon-Ming (326 → 311 ms). Against stock: -12.4 % for us, -13.1 % for them.
- Chon-Ming's INT8 export-optimization step includes K-pad; without it, the int8 GEMMs with K = 4304 and 10928
  fall back to bf16/f16 (his `metadata.json`). Our stock IR already had `--hidden-alignment 64`, so that gain is
  in our stock number, not in our export-optimization step.
- Their plugin patches add on top. Patches 2 and 5 target Xe3 iGPUs; on the B70, patch 1
  (ScatterElementsUpdate, 3.2 ms here) and the INT8 MVN/RMS DynamicQuantize fusion (3, 4) are the relevant ones.
  Measured on the B70: INT8 asym 78.3 → 75.1 ms (-4.1 %), against -7.6 % on the B390. No B70 profile
  with the patches yet.
- INT8 sym failed the `any:fp8` parity bar on the 1/16 IR (1.50e-1 max), but in closed loop the optimized
  INT8 sym IR with the plugin patches scores 72.8 % on the full RoboCasa protocol, 1 point above INT8 asym
  (see [INT8 sym, full protocol](#result-int8-sym-full-protocol-24-tasks--50-episodes)).

**Arc B390 (iGPU of the Core Ultra X7 358H NUC, 30 GB shared RAM).** Stock OpenVINO 2026.4.1, f16
inference precision (device default), fixture `000000`. The INT8 asym "before" IR is the 1/16 one
that gave 290.7 ms on 2026-11-18; it was re-measured on an idle machine (1 × 30 calls). The f16 and
INT8 sym "before" rows are the 2026-11-18 numbers from the RoboCasa latency table (1/16 IRs, not
re-measured). The optimized rows are 2 × 50 calls; f16 and INT8 sym were measured on 2026-12-02.

| IR | get_action | model | GPU device time (`PERF_COUNT`) |
|---|---|---|---|
| f16 `_a64` (before, 1/16 IR, 2026-11-18) | 395.1 ms | 393.6 ms | — |
| f16 `_a128_opt` | **368.7 ms (-6.7 %)** | 367.2 ms | — |
| INT8 sym `_a64_int8` (before, 1/16 IR, 2026-11-18) | 279.0 ms | 277.5 ms | — |
| INT8 sym `_a128_opt_int8sym` | **247.9 ms (-11.1 %)** | 246.4 ms | — |
| INT8 asym `_a64_int8asym` (before, 1/16 IR) | 283.0 ms | 281.5 ms | 273.1 ms |
| INT8 asym `_a128_opt_int8asym` | **251.7 ms (-11.1 %)** | 250.2 ms | 242.1 ms |
| INT8 sym `_a128_opt_int8sym`, + OV plugin patches | **224.6 ms (-9.4 %)** | 223.1 ms | — |
| INT8 asym `_a128_opt_int8asym`, + OV plugin patches | **232.6 ms (-7.6 %)** | 231.0 ms | — |
| f16 `_a128_opt`, + OV plugin patches | **346.1 ms (-6.1 %)** | 344.7 ms | — |

The last three rows (2026-12-03, 2 × 50 calls; f16 repeats 346.2 / 346.0 ms) run the same IRs on a source
build of OpenVINO at `2abe4c9` with Chon-Ming's plugin patches, through `PYTHONPATH`/`LD_LIBRARY_PATH`
pointing at the build tree; no re-export. Their percentages are against the optimized rows above. Against
the stock IRs: f16 395.1 → 346.1 ms (-12.4 %), INT8 sym 279.0 → 224.6 ms (-19.5 %), INT8 asym 283.0 →
232.6 ms (-17.8 %).

- f16 gains less than INT8: -26.4 ms (-6.7 %) against about -31 ms (-11 %) for both INT8 IRs. On the
  B70 it is -9 % vs -13 %. The f16 IRs on the B390 have not been profiled, so the breakdown is unknown.
  The plugin patches add a similar step to all three: f16 -6.1 %, INT8 sym -9.4 %, INT8 asym -7.6 %.
- The 2026-11-18 asym number (290.7 ms) was 3 % above the idle re-measurement (283.0 ms). If the f16
  and sym "before" numbers are inflated the same way, their gains are overstated by up to 3 points.
- INT8 sym is 3.8 ms faster than asym here, as on the B70 (about 3 ms). Its parity on the optimized IR
  has not been checked; on the 1/16 IR it failed the `any:fp8` bar (1.50e-1 max).

Device time per call by op type (`/tmp/ov_prof_types.py <export> <fixture>`, mean of 10 calls):

| Op type | `_a64_int8asym` | `_a128_opt_int8asym` |
|---|---|---|
| FullyConnectedCompressed (INT8 GEMM) | 141.4 ms | 141.6 ms |
| Transpose | 25.6 ms | 21.5 ms |
| DynamicQuantize | 16.0 ms | 15.9 ms |
| SDPA (fused, `ocl::sdpa::opt`) | 12.8 ms | 15.6 ms (now includes the text layers) |
| Crop + Split | 14.5 ms | 1.1 ms |
| MatMul + Softmax (unfused attention) | 11.0 ms | 0.4 ms |
| ScatterElementsUpdate | 10.9 ms | 10.8 ms |
| NonZero | 4.8 ms | — |
| **Total device time** | **273.1 ms** | **242.1 ms** |

- The gain (-11 %) is close to the B70's (-12.7 %), and it comes from the same ops.
- Discard the first measurement of 342.5 ms. It was taken right after the export and quantize on the
  same box, and three idle-machine runs since gave 251.7 to 251.8 ms. Bench the B390 on an idle machine:
  it shares its 30 GB of RAM with the GPU, and swap was in use after the export.
- The remaining gap to Chon-Ming's 197.8 ms (INT8 asym, all patches, Robinson with 9600 MT/s memory, bf16
  graphs) lies in the ops their plugin patches target:
  - ScatterElementsUpdate still runs the reference kernel (3 × 3.6 ms; patch 1).
  - DynamicQuantize runs as 421 separate kernels (patches 3 and 4).
  - The INT8 GEMMs take 141.6 ms (patch 5, worth about 8 % of the backbone on their box).
- 20.5 ms of `permute_ref` Transposes remain, the largest (6.7 ms) in the motion block's
  `stss_transformation`.
- Every SDPA reports `ocl::sdpa::opt` in the profile. That is the name of the SDPA implementation, which
  holds both the generic OpenCL kernels and the XMX micro kernel that patch 2 retunes, so the profile does
  not show which of the two ran. A kernel trace or a debug build of OpenVINO is needed to tell.

**Commands.**

```bash
cd ~/git/RLDX-1; S=run_scripts/export/rldx_openvino.py
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-ROBOCASA --observation fixtures/robocasa/000000 \
    --hidden-alignment 128 --output exports/rldx11_robocasa_ov_a128_opt
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a128_opt \
    --output exports/rldx11_robocasa_ov_a128_opt_int8asym --mode int8_asym
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a128_opt \
    --output exports/rldx11_robocasa_ov_a128_opt_int8sym --mode int8_sym
# Run once per IR (_a128_opt, _a128_opt_int8sym, _a128_opt_int8asym)
.venv/bin/python $S bench --backend openvino --export-dir exports/rldx11_robocasa_ov_a128_opt_int8asym \
    --ov-device GPU.0 --observation fixtures/robocasa/000000 --iters 50
.venv/bin/python $S parity --export-dir exports/rldx11_robocasa_ov_a128_opt_int8asym --fixtures fixtures/robocasa \
    --ref-dtype fp32 --ref-cache fixtures/rldx11_robocasa_ref_fp32.npz --ov-devices GPU.0 --atol 0.15
```

Logs, bench and parity reports are in `RLDX-1/results/ov_opt/`. The export took about 3 min on this machine.

**Status.** Done: f16, INT8 sym and INT8 asym on the B390 (above). Done 2026-12-04: full-protocol closed
loop of the INT8 sym IR with the plugin patches on the B70 (72.8 %). Done 2026-12-18: full-protocol closed
loop of the optimized f16 IR (layout fix, `c9a0929` build, 71.6 %). Not done yet: closed-loop RoboCasa on
the optimized INT8 asym IR, re-exports of GR-1 and LIBERO, a `PERF_COUNT` profile of the f16 and INT8 sym IRs on the B390,
INT8 sym parity on the optimized IR, a `PERF_COUNT` profile with the plugin patches on the B390 and the
B70, and the optimized INT8 sym IR on stock OpenVINO on the B70. Done 2026-12-03: Chon-Ming's plugin
patches on the B70 (INT8 sym 71.8 ms, INT8 asym 75.1 ms) and f16 on the B390 (346.1 ms).

### Chon-Ming's workspace update (2026-12-09)

`RLWRLD-RLDX-1.1-ROBOCASA-main-dec-9` compared with the 2026-11-30 snapshot `RLWRLD-RLDX-1.1-ROBOCASA-main`
(plain folders without git history, compared with `diff -r`). Unchanged: the model pin (`v1.1.0`), export
patches 1 (static `index_copy`) and 3 (batched vision SDPA), `rldx_ov.py`, `quantize_pad.py` and `asym2sym.py`.

**1. The IR rewrites moved into the OpenVINO GPU plugin.** `export_optimized.py` no longer applies Fix 1/2
(qkv unbind split), Fix 4 (boolean SDPA mask to additive) or the K-pad to 128. `pad_ir.py`, `verify_pad.py`
and the `--fixes` / `--kpad` flags are gone. The optimized IR is now the torch export with patches 1 + 3 only,
and the INT8 IRs are quantized from it without padding.

**2. The plugin patch series grew from 5 to 9 patches and moved to a new base:** OpenVINO `2abe4c9` →
`c9a09296d2a13e`, oneDNN `9c7a3b6d6cf4` → `ea401d0eac9f`.

| dec-9 patch | What it does | OpenVINO PR | 2026-11-30 series | Acts on our IRs? |
|---|---|---|---|---|
| `0001-GPU-...` | ScatterElementsUpdate atomic-free row reduce, now sum/mean/min/max | #40578 | patch 1 (sum only) | yes (3 nodes) |
| `0009-...` | review follow-up to #40578: i32 indices, fused post-ops, tests | #40578 | new | yes |
| `0002`, `0003` | symmetric int8 DynamicQuantize fused into MVN / RMS | #40592 | patches 3, 4 | yes, INT8 IRs |
| `0007` | same fusion into SwiGLU | #40854 | new | yes, INT8 IRs |
| `0004` | boolean SDPA mask → `Select(mask, 0, -inf)`, so SDPA stays fused (replaces Fix 4) | #40605 | new | no: our text SDPA already gets a float mask and 4D KV |
| `0005` | unset DQ group size → largest of 128 / 64 / 32 dividing K (replaces the K-pad) | #40660 (closed) | new | `_a64*` IRs only (K 10,944 → group 64); `_a128*` are already 128-aligned |
| `0006` | `FullyConnectedUnbindSplit`: fused qkv FC split into one FC per part (replaces Fix 1 + 2) | #40799 | new | no: `split_qkv()` already exports three projections |
| `0001-onednn` | Xe3 arch-`H` int8 GEMM `kernel.db` row, regenerated for the new oneDNN pin | oneDNN #6754 (merged) | patch 5 | B390 only |
| dropped | Xe3 SDPA micro-kernel tiles | #40538 (closed) | patch 2 | the new base uses `sdpa_ocl` (#38441) |

On the B390 the rebase alone moved INT8 sym from 133.4 to 130.6 ms (backbone) and 52.6 to 51.4 ms (denoise).

**3. The K-pad is dropped because it is neutral on Xe3, not on a dGPU.** Patch 0005 leaves a K with no
32-aligned divisor on 16-bit activations. Without padding, the RLDX MLP widths (10,922 and 4,304) have none.
On the B390 that costs nothing (backbone 150.2 vs 150.0 ms with and without the K-pad), but the patch's own
measurement shows the 8-bit path about 2× faster on a discrete card. On the B70, keep `--hidden-alignment`:
64 is enough with patch 0005, 128 without it.

**4. New B390 numbers** (`model_enabling_report.md`, filled in since 11-30). PTL box: Arc B390, Core Ultra X7
358H, 61 GiB LPDDR5 at 9600 MT/s. Per graph: `benchmark_app -hint latency -nireq 1`, median. Whole step: Python
harness including the host planner.

| Arm | backbone | denoise | Whole policy step |
|---|---|---|---|
| PyTorch XPU bf16 eager | 359.3 ms | 118.6 ms | 484.7 ms |
| PyTorch XPU bf16 `compile(max-autotune)` | 225.8 ms | 101.4 ms | 391.9 ms (8 graph breaks in place) |
| OV bf16 stock IR | 267.4 ms | not measured | 377.9 ms |
| OV bf16 optimized IR | 218.7 ms | 96.7 ms | not measured |
| OV INT8 sym, pre-rebase build + old patches | 140.0 ms | 53.6 ms | **198.7 ms** |
| OV INT8 sym, `c9a0929` + 9 patches | **130.6 ms** | **51.4 ms** | about 187 ms (derived, not measured) |

- Closed loop on the B390, full RoboCasa protocol (1,200 episodes, `ptl-test`): INT8 sym **71.4 %** (857/1,200),
  INT8 asym **72.3 %** (868/1,200). Ours on the B70: INT8 sym 72.75 %, INT8 asym 71.75 %. All four are inside
  each other's ±2.5-point interval.
- Single-step action cosine vs the torch golden: bf16 optimized 0.9999997, INT8 sym 0.9933, INT8 asym 0.9951.
- INT8 sym uses 6.73 GB host memory, against 12.00 GB for bf16.
- Both INT8 graphs run near the B390 memory roof: backbone 113.5 GB/s, denoise about 108 GB/s, against a
  measured GEMM roof of 113 to 122 GB/s.
- Rejected, not to reopen: INT4 weight-only (action cosine 0.78 to 0.94), FP8 W8A8 (slower than INT8), W8A16
  (171.4 vs 137.6 ms backbone), per-token activation scales (146.1 ms), K-pad (neutral on the B390).
- Remaining levers he lists: pipelining the host planner (about 2.5 % of wall time) and the denoise's small
  ops (about 1.5 ms).

Compared with ours: our B390 INT8 sym with the old patches takes 224.6 ms per `get_action`, his whole step
198.7 ms on his pre-rebase build. Our NUC's memory runs at 8533 MT/s against his 9600 MT/s:
224.6 × 8533 / 9600 ≈ 199.6 ms. For graphs at the memory roof, the memory speed alone accounts for the gap.

**Measured on our B390 (2026-12-11).** OpenVINO `2027.0.0-24246-c9a09296d2a` (wheel built from `c9a0929` +
the 9 patches, installed in the RLDX-1 venv), same `_a128_opt` INT8 IRs as before, no re-export (on the NUC
they are named `exports/rldx11_robocasa_ov_opt_a128_int8{sym,asym}`). `bench`, fixture `000000`, f16
inference precision (device default), 2 × 50 calls after 10 warm-up.

| IR | get_action | model | repeats | vs old patches (`2abe4c9`) | vs stock, optimized IR | vs stock, 1/16 IR |
|---|---|---|---|---|---|---|
| INT8 sym `_a128_opt_int8sym` | **214.1 ms** | 212.6 ms | 214.2 / 214.0 | 224.6 → 214.1 (-4.7 %) | 247.9 → 214.1 (-13.6 %) | 279.0 → 214.1 (-23.3 %) |
| INT8 asym `_a128_opt_int8asym` | **219.9 ms** | 218.3 ms | 220.0 / 219.8 | 232.6 → 219.9 (-5.5 %) | 251.7 → 219.9 (-12.6 %) | 283.0 → 219.9 (-22.3 %) |

- The new series gains another 10.5 ms (sym) and 12.7 ms (asym) on top of the old patches. Sym stays
  faster than asym, by 5.8 ms (8.0 ms with the old patches).
- Scaling by memory speed (214.1 × 8533 / 9600 ≈ 190.3 ms vs his derived 187 ms) suggested the memory speed
  explains the gap. Running his IR on the same NUC shows it does not: see the next subsection.
- The f16 IR has not been benched on this build yet, and INT8 parity is still open: the SwiGLU
  DynamicQuantize fusion (0007) changes INT8 numerics. The B70 numbers are below.

**Measured on our B70 (2026-12-11).** OpenVINO `2027.0.0-24246-c9a09296d2a` (same wheel as on the B390),
`Intel(R) Arc(TM) Pro B70 Graphics`. The IRs were re-exported from commit `88578f2`, which includes the
vision-attention layout fix of the [next subsection](#gap-to-chon-mings-ir-on-the-same-nuc-2026-12-11)
(`--hidden-alignment 128`, then `quantize --mode int8_sym` / `int8_asym`; named
`exports/rldx11_robocasa_ov_opt_a128{,_int8sym,_int8asym}` on this machine). `bench`, fixture `000000`, f16
inference precision (device default), 2 × 50 calls after 10 warm-up, run twice per IR; the table gives the
mean of the two runs.

| IR | get_action | model | repeats | vs old patches (`2abe4c9`) | vs stock, optimized IR | vs stock, 1/16 IR |
|---|---|---|---|---|---|---|
| INT8 sym, fix | **67.1 ms** | 65.8 ms | 66.9 / 67.1, 67.2 / 67.2 | 71.8 → 67.1 (-6.5 %) | not measured | 86.7 → 67.1 (-22.6 %) |
| INT8 asym, fix | **69.6 ms** | 68.2 ms | 69.5 / 69.5, 69.5 / 69.6 | 75.1 → 69.6 (-7.3 %) | 78.3 → 69.6 (-11.1 %) | 89.7 → 69.6 (-22.4 %) |

- Two things change at once against the old-patch rows: the OpenVINO build (`2abe4c9` → `c9a0929` + 9 patches)
  and the IR (layout fix). The old `_a128_opt*` IRs are not on this machine any more, so the two cannot be
  separated here. On the B390 the fix was worth 14 ms of GPU time; on the B70 all Transposes took 4.0 ms in
  the f16 profile, so most of the B70 gain is likely the build.
- Sym stays faster than asym, by 2.5 ms (3.3 ms with the old patches).
- The B390 is 3.0 times slower than the B70 for INT8 sym (200.1 vs 67.1 ms).
- Closed loop of the INT8 sym IR on this build: 73.25 % on the full protocol, see
  [INT8 sym on the `c9a0929` build](#result-int8-sym-on-the-c9a0929-build-full-protocol-24-tasks--50-episodes).
- Not done yet: latency of the f16 IR (`rldx11_robocasa_ov_opt_a128`, exported) on this build and INT8
  parity. Its closed loop is done on another B70 host: 71.6 %, see
  [f16 on the `c9a0929` build](#result-f16-on-the-c9a0929-build-full-protocol-24-tasks--50-episodes).

#### Gap to Chon-Ming's IR on the same NUC (2026-12-11)

Chon-Ming reported about 198 ms for INT8 sym on a B390 NUC with 8533 MT/s memory, against our 214.1 ms. To
compare like for like, his `dev-9` workspace was run on our NUC: his export chain (`build_ir.sh`: export patches
1 + 3, NNCF `INT8_ASYM`, `asym2sym.py`) and his two measurement methods, with the same `c9a0929` wheel as ours.

**His two numbers.** `ov_export_scripts/bench.sh` runs `benchmark_app` per graph (`-hint latency -api async
-nireq 1 -niter 50`, real inputs, denoise at `-infer_precision bf16`). His whole-step number is the median of 20
`RldxOvPolicy.predict` calls, host planner included (there is no script for it; `demo.py` makes one call). The
"198 ms" is the `benchmark_app` sum. His `model_enabling_report.md` lists 198.7 ms as a whole-step number, but
measured on his 9600 MT/s box on the pre-rebase build.

| Measurement, B390 NUC, `c9a0929` | His IR (2 graphs, bf16) | Ours before | **Ours after the fix** |
|---|---|---|---|
| Sum of GPU kernel times (`-report_type average_counters`) | 136.0 + 53.5 = 189.5 ms | 204.1 ms | **190.7 ms** |
| `benchmark_app` median | 141.2 + 55.6 = 196.8 ms | 211.3 ms | **197.3 ms** (197.3 / 197.4 / 197.4) |
| Time inside OpenVINO from Python | 149.9 + 56.7 = 206.6 ms | 212.6 ms (`bench` model) | **198.6 ms** |
| Whole policy step | **212.5 ms** (planner 4.5, decode 0.2) | 214.1 ms (`bench` `get_action`) | **200.1 ms** (200.1 / 200.0) |

- Each row adds one layer: kernel launch gaps and host-side scheduling (about 7 ms for both IRs), then the
  Python call and input copies, then the host planner and decode.
- Our whole step is now 12.4 ms faster than his. His IR loses about 16 ms to Python and host work, ours about
  3 ms: he feeds 19 MB of pre-patchified `pixel_values` as f32 over two calls, and his planner takes 4.5 ms; our
  graph takes the raw `uint8` frames (2.4 MB) and patchifies on the GPU.
- His IR on our NUC is about 8 % slower than on his 9600 MT/s box (backbone 130.6 → 141.2 ms, denoise
  51.4 → 55.6 ms), less than the 12.5 % memory-speed ratio.

**Where the 14.6 ms of GPU time went** (per op type; his = backbone + denoise):

| Op type | His | Ours before | Ours after | After − his | Cause |
|---|---|---|---|---|---|
| Transpose | 2.22 ms | 14.49 ms | 1.66 ms | -0.56 | 81 `permute_ref` kernels in the vision attention, removed by the fix |
| RoPE | 4.37 | 9.29 | 7.97 | +3.60 | Text: our q/k norm runs inside the RoPE kernel (about +1.9 ms net of RMS); vision: 1.9 ms slower, not explained |
| DynamicQuantize | 2.69 | 10.18 | 10.31 | +7.62 | 27 kernels (0.28 ms each) on the vision `linear_fc2` input (3072 × 4352): the 128 K-pad puts that FC on int8 activations |
| FullyConnectedCompressed | 139.73 | 129.38 | 129.51 | -10.22 | His vision `linear_fc2` (17.7 ms) and denoise `w3` (7.7 ms) run on 16-bit activations (K 4304 and 10928 have no 32-aligned divisor) |
| RMS | 4.06 | 2.36 | 2.36 | -1.70 | His text q/k norm runs as separate `rms` kernels |
| Gather | 1.12 | 2.49 | 2.47 | +1.35 | `repeat_interleave` of the text K/V heads (1.45 ms); his SDPA takes the 8 KV heads directly |
| GLU | 5.47 | 4.74 | 4.73 | -0.74 | |
| **Total** | **189.54** | **204.12** | **190.66** | **+1.12** | |

**The fix.** In the batched vision attention, q/k/v went `[S, H, D]` → `transpose(0, 1)` → `reshape(H, images,
chunk, D)` → `transpose(0, 1)`. The reshape between the two permutes stops OpenVINO from folding them into the SDPA
input order, so the first one ran as its own `permute_ref` kernel for q, k and v in all 27 blocks (about 0.16 ms
each). Chon-Ming's export patch 3 goes straight from `[S, H, D]` with `reshape(images, chunk, H, D).permute(0, 2,
1, 3)`. Ours now does the same: identical output in torch (`torch.equal`), OV CPU f32 vs torch fp32 1.1e-3 as
before. The vision RoPE also got 1.3 ms faster.

**What is left** (none of it changed yet):
- The K-pad on the vision MLP is about +0.9 ms net here (quantize kernels +7.5 ms, int8 GEMM -6.6 ms). An export
  flag that pads only the action model's `w3` would remove it on the B390; on the B70 the int8 path is about 2×
  faster, so keep the pad there.
- The text q/k norm fused into RoPE and the KV `repeat_interleave` cost about 3 ms together. His `torch.export`
  trace keeps the 8 KV heads and SDPA stays fused on this build.
- The vision RoPE is still 1.9 ms slower than his with the same shapes and kernel; the cause is not known.
- Not done yet: INT8 sym parity on the new IR, f16 and INT8 asym re-exports on the B390. The B70 re-exports
  are done (INT8 sym 67.1 ms, asym 69.6 ms; see above).

**Commands.** Ours (NUC, `c9a0929` wheel in the venv):

```bash
cd ~/git/RLDX-1; S=run_scripts/export/rldx_openvino.py
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-ROBOCASA --observation fixtures/robocasa/000000 \
    --hidden-alignment 128 --output exports/rldx11_robocasa_ov_opt_a128_tfix
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_opt_a128_tfix \
    --output exports/rldx11_robocasa_ov_opt_a128_tfix_int8sym --mode int8_sym
.venv/bin/python $S bench --backend openvino --export-dir exports/rldx11_robocasa_ov_opt_a128_tfix_int8sym \
    --ov-device GPU.0 --observation fixtures/robocasa/000000 --iters 50
# benchmark_app: dump one real feed (wrap OpenVINORuntime.request.infer, save each input as <name>.npy), then
.venv/bin/benchmark_app -m exports/rldx11_robocasa_ov_opt_a128_tfix_int8sym/rldx.xml -d GPU.0 -hint latency \
    -api async -nireq 1 -niter 50 -i "$MAP" -iop position_ids:i64,raw_images.0:u8 \
    [-report_type average_counters -report_folder <dir>]
```

His (`~/git/RLWRLD-RLDX-1.1-ROBOCASA-main-dev-9`, reusing the RLDX-1 venv instead of his 8.7 GB torch-XPU venv):

```bash
cd ~/git/RLWRLD-RLDX-1.1-ROBOCASA-main-dev-9
export PY=~/git/RLDX-1/.venv/bin/python CKPT=~/rldx_work/ckpt OV_INSTALL=/nonexistent
export OV_BUILD=~/git/RLDX-1/.venv/lib/python3.10/site-packages/openvino/libs   # the c9a0 wheel, not ~/openvino (2abe4c9)
export BENCH=~/git/RLDX-1/.venv/bin/benchmark_app
MODEL_SOURCE_SRC=~/git/RLDX-1 bash scripts/fetch_model_source.sh
STOCK=0 bash ov_export_scripts/build_ir.sh
VARIANT=int8_sym bash scripts/fetch_assets.sh --bench-inputs
# The Python benchmark_app rejects uint8 .npy for bool inputs: convert pad_mask, motion_slot, compress to bool
DEV=GPU.0 NITER=50 bash ov_export_scripts/bench.sh both int8_sym        # COUNTERS=1 for per-layer times
# Whole step: RldxOvPolicy(device="GPU.0", variant="int8_sym"), demo.synthetic_observation, 5 warm-up + 20 predict()
```

**What it means for `dev-1.1`.** One change is needed: the vision-attention layout fix above (14 ms on the
B390). Otherwise `dev-1.1` already does Fix 1/2/4 and the
K-pad in torch (`split_qkv()`, additive mask with `repeat_interleave` KV, `--hidden-alignment`), so the
existing `_a128_opt*` IRs run on the new build without a re-export (the fix needs one). The new patches that act on them are the scatter
kernel (0001, 0009), the DynamicQuantize fusions (0002, 0003, 0007; INT8 only, the only ones that change
numerics), the `sdpa_ocl` base and, on the B390 only, the oneDNN row. The torch-level changes still pay off:
they make stock OpenVINO fast as well, the f16 IR needs `split_qkv()` (patch 0006 needs a byte-wide weight),
and patch 0004 alone does not fuse our 5D GQA text attention.

**Commands** (B70; on the B390 the same with the IRs copied over). Build the new series in a separate tree:
`~/openvino` stays at `2abe4c9` with the old patches, to reproduce the earlier numbers. For a new machine, use
the wheel build in [Running latency and parity on a new machine](#running-latency-and-parity-on-a-new-machine)
instead of steps 1 and 2 here.

```bash
# 1. OpenVINO c9a0929 + the 9 patches. Python bindings for the RLDX-1 venv (Python 3.10)
git clone https://github.com/intel-sandbox/RLWRLD-RLDX-1.1-ROBOCASA.git ~/git/RLWRLD-RLDX-1.1-ROBOCASA
P=~/git/RLWRLD-RLDX-1.1-ROBOCASA/patches/ov
git clone https://github.com/openvinotoolkit/openvino.git ~/openvino-c9a0 && cd ~/openvino-c9a0
git checkout c9a09296d2a13e && git submodule update --init --recursive
(cd src/plugins/intel_gpu/thirdparty/onednn_gpu && git checkout ea401d0eac9f && git apply "$P"/0001-onednn.patch)
for p in "$P"/0001-GPU-*.patch "$P"/000{2,3,4,5,6,7,9}-*.patch; do
  git apply --check "$p" && git apply "$p" && echo "applied $(basename "$p")" || break
done
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_INTEL_GPU=ON -DENABLE_PYTHON=ON \
    -DPython3_EXECUTABLE=$HOME/git/RLDX-1/.venv/bin/python
cmake --build build -j"$(nproc)"

# 2. Use the build tree instead of the pip openvino (the runners inherit the environment)
cd ~/git/RLDX-1; S=run_scripts/export/rldx_openvino.py; R=run_scripts/export/eval_robocasa_openvino.sh
OVB=~/openvino-c9a0/bin/intel64/Release
export PYTHONPATH=$OVB/python LD_LIBRARY_PATH=$OVB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
.venv/bin/python -c "import openvino as ov; print(ov.get_version())"   # must name c9a0929, not 2abe4c9

# 3. Latency on the existing IRs (no re-export). Compare with 71.8 / 75.1 ms (old patches) and 97.4 ms (f16, stock)
for d in rldx11_robocasa_ov_a128_opt_int8sym rldx11_robocasa_ov_a128_opt_int8asym rldx11_robocasa_ov_a128_opt; do
  .venv/bin/python $S bench --backend openvino --export-dir exports/$d --ov-device GPU.0 \
      --observation fixtures/robocasa/000000 --iters 50 --report results/ov_opt/bench_c9a0_$d.json
done

# 4. Parity: the SwiGLU DQ fusion (0007) changes INT8 numerics. INT8 sym parity was never run on this IR
.venv/bin/python $S parity --export-dir exports/rldx11_robocasa_ov_a128_opt_int8sym --fixtures fixtures/robocasa \
    --ref-dtype fp32 --ref-cache fixtures/rldx11_robocasa_ref_fp32.npz --ov-devices GPU.0 --atol 0.15

# 5. Closed loop. New RUN_NAME: manifest.json does not record the OpenVINO build, so a resume would mix builds
N_EPISODES=5 TASKS=OpenDrawer,TurnOnStove bash $R rldx11_ov_a128_opt_int8sym_c9a0_smoke \
    exports/rldx11_robocasa_ov_a128_opt_int8sym GPU.0 2
nohup env N_EPISODES=50 bash $R rldx11_ov_a128_opt_int8sym_c9a0 \
    exports/rldx11_robocasa_ov_a128_opt_int8sym GPU.0 > results/ov_opt/robocasa_c9a0.log 2>&1 &

# Optional: check that patch 0006 replaces split_qkv() for INT8 (stock vs c9a0929 build, bench both)
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-ROBOCASA --observation fixtures/robocasa/000000 \
    --hidden-alignment 128 --no-split-vision-qkv --output exports/rldx11_robocasa_ov_a128_opt_noqkv
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a128_opt_noqkv \
    --output exports/rldx11_robocasa_ov_a128_opt_noqkv_int8sym --mode int8_sym
```

## Precision

| Part | f16 export | INT8 export |
|---|---|---|
| Linear weights (all 274 MatMuls with constant weights) | FP16 | INT8, symmetric, one scale per output channel (NNCF `int8_sym`) |
| Linear activations | FP16 | INT8, quantized per token at runtime by the GPU plugin (on by default once weights are INT8) |
| Everything else (norms, SDPA, RoPE, residual adds) | FP16 | FP16 |
| MSAT f16 overflow fix | see below | see below |

- **The OV analogue of RLDX's `any:fp8`.** `any:fp8` is W8A8 e4m3 with one scale per weight channel and
  activation scales computed per row on every call, with no calibration (`torch._scaled_mm`). Xe2 has no
  FP8 matrix units, so the closest OV recipe is INT8 W8A8 with the same scale structure: per-channel
  weights, dynamic per-token activations, and no calibration data.
- **f16 overflow.** Without the fix, the MSAT single-stream residual goes above the f16 limit of
  65,504: 73k to 111k on our RoboCasa and LIBERO inputs, up to 385k on GR-1 (upstream). Only the 64
  cognition rows overflow; the state and action rows stay below about 2k. The export scales the
  cognition rows by 1/64 (`--vl-row-scale`, see
  [f16 overflow: upstream's fix](#f16-overflow-upstreams-fix)). This is exact in fp32 apart from the
  norm eps on those rows; the GR-1 cognition-row peak drops from 3.47e5 to 5.4e3. Quantization neither
  fixes nor worsens the overflow: INT8 matmul outputs go back to f16 before the residual add. The
  rescale must therefore stay, and quantization is applied to the rescaled IR. Two recipes appear in
  this report:
  - **Upstream's VL-row rescale, 1/64** (current): every IR now in `exports/` (`vl_row_scale: 0.015625`
    in `rldx_openvino.json`): the `_a64*` RoboCasa and GR-1 IRs (2026-11-20, which overwrote the 1/16
    RoboCasa ones) and the optimized `_opt*` RoboCasa IRs (2026-12-01 and 2026-12-03). The B70 `bench`
    numbers, the 2026-11-20 RoboCasa smoke run, all export-optimization results and everything on GR-1
    use them.
  - **1/16 on the whole state-action residual stream** (superseded): every writer to the stream was
    divided by 16 and the norm eps adjusted (peak after rescaling about 4.6k to 7k). Still used by all
    LIBERO results (those IRs are gone), the parity table in the RoboCasa readiness section, the RoboCasa
    `benchmark_app` and B390 columns and the B390 "before" rows.
- **Hidden alignment matters.** The action model's SwiGLU width is 10,922, not a multiple of 64. With
  INT8 weights, `vl_mlp.w3` (K=10,922) fell back to a slow path at 1.35 ms per call, which made INT8
  slower than f16 overall. `--hidden-alignment 64` zero-pads the width to 10,944, the same padding
  RLDX-1.1 applies at load for its `any:*` presets. The padding is exact (0.0 difference in fp32) and
  removes the fallback. The `_a64*` IRs (closed-loop runs) use 64. The newer optimized `_a128_opt*` IRs
  use 128 (width 11,008, as in Chon-Ming's K-pad). Over 64, that gains nothing in f16 and about 1 % in
  INT8 (see [RoboCasa export optimizations](#robocasa-export-optimizations-from-chon-ming-2026-12-01)).

## LIBERO latency

Median `get_action` time per call: batch 1, 2 × 50 calls after 10 warm-up calls. "Model" is time
inside the OV infer request. The input is a blank observation: the graph has static shapes and a fixed
number of denoising steps, so timing does not depend on the input content (a recorded observation and
a blank one both give 38.5 ms on the padded INT8 IR).

| Variant (B70, f16 inference precision) | get_action (ms) | model (ms) |
|---|---|---|
| f16 IR, unpadded widths | 55.6 | 54.3 |
| f16 IR, `--hidden-alignment 64` | 54.7 | 53.5 |
| INT8 weights, unpadded | 59.5 | 58.2 |
| INT8 weights, unpadded, action-model `w3` kept f16 | 40.5 | 39.3 |
| **INT8 weights, `--hidden-alignment 64`** | **38.5** | **37.4** |
| INT8 + explicit `DYNAMIC_QUANTIZATION_GROUP_SIZE=32` | 64.3 | 63.1 |
| INT8 + explicit `DYNAMIC_QUANTIZATION_GROUP_SIZE=128` or per-token | 59.5 | 58.3 |
| *Reference: torch `eager` bf16 on RTX 3090 (same checkpoint, 5-call smoke test)* | *110.7* | *108.4* |

The explicit group-size rows were measured on the unpadded INT8 IR. Group 32 is slower; 128 and
per-token match the default (the GPU already quantizes activations dynamically).

GPU profile, device time by region (unpadded IRs; the padded INT8 IR has not been profiled):

| Region | f16 | INT8 (unpadded) |
|---|---|---|
| Text backbone (18 layers) | 19.1 ms | 11.8 ms |
| Vision encoder | 7.5 ms | 6.2 ms |
| Action model (MSAT, 4 denoising steps) | 23.0 ms | 34.3 ms (`w3` fallback) |
| Total device time | 50.7 ms | 54.5 ms |

In the f16 IR, 83 % of device time is FullyConnected. The text `gate_up_proj` layers run at roughly
80 % of the B70's 608 GB/s, i.e. they are bandwidth-bound, which is why INT8 weights pay off there.

## LIBERO open-loop parity

Normalized action chunk compared with torch fp32 on CPU, 8 recorded LIBERO observations, shared noise.

| Export (B70 f16 precision) | max \|diff\| | mean \|diff\| | min cosine | NaN | Result (atol 5e-2) |
|---|---|---|---|---|---|
| f16 (unpadded) | 2.58e-2 | 7.4e-5 | 0.99998 | no | PASS |
| INT8, `w3` kept f16 (unpadded) | 1.25e-1 | 9.3e-4 | 0.99813 | no | FAIL |
| **INT8, padded to 64** | **1.07e-1** | **9.6e-4** | **0.99839** | no | FAIL |

Decoded max \|diff\| for INT8 (padded): `eef_pos_delta` 6.2e-2, `eef_rot_delta` 8.4e-3,
`gripper_close` 1.07e-1 (the gripper output is thresholded downstream).

## Closed-loop accuracy (LIBERO, OV on the B70)

40 tasks × 10 episodes, max 720 steps, 5 actions per call, batch 1, 4 tasks in parallel, same script and
settings for both runs. Outputs are in `RLDX-1/output_final/libero/rldx11_ov_f16/` and
`RLDX-1/output_final/libero/rldx11_ov_int8/`.

| Suite | OV f16 | OV INT8 | Mean steps f16 / INT8 (all) |
|---|---|---|---|
| LIBERO-Long (`libero_10`) | 96.0 % (96/100) | 96.0 % (96/100) | 55 / 55 |
| LIBERO-Goal | 97.0 % (97/100) | 96.0 % (96/100) | 27 / 27 |
| LIBERO-Object | 98.0 % (98/100) | 98.0 % (98/100) | 30 / 30 |
| LIBERO-Spatial | 99.0 % (99/100) | 99.0 % (99/100) | 23 / 22 |
| **Average** | **97.5 % (390/400)** | **97.25 % (389/400)** | 34 / 34 |

"Steps" are policy calls, 5 actions each. Episode lengths are the same, so INT8 does not make the
policy slower to finish tasks.

Tasks where the two runs differ (successes out of 10); the flips go both ways:

| Task | f16 | INT8 |
|---|---|---|
| `LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket` | 9 | 10 |
| `KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it` | 10 | 9 |
| `open_the_top_drawer_and_put_the_bowl_inside` | 9 | 8 |
| `push_the_plate_to_the_front_of_the_stove` | 10 | 9 |
| `put_the_bowl_on_the_plate` | 9 | 10 |
| `pick_up_the_bbq_sauce_and_place_it_in_the_basket` | 8 | 9 |
| `pick_up_the_tomato_sauce_and_place_it_in_the_basket` | 10 | 9 |

The hardest task is the same in both runs: `KITCHEN_SCENE8_put_both_moka_pots_on_the_stove` (8/10).

| Run | Policy calls | Summed task time (4 parallel) | Server errors / rejected requests |
|---|---|---|---|
| OV f16 | 13,542 | 3,744 s | none |
| OV INT8 | 13,447 | 3,367 s (-10 %) | none |

Caveats:
- With n=400, the 95 % binomial interval is about ±1.6 percentage points, so the 0.25-point gap is
  noise. Per-task rates (n=10) are noisy.
- Upstream reports 97.9 % for `RLDX-1.1-FT-LIBERO`, which is a different checkpoint from `-IMG`, with
  50 episodes per task. A torch run of `-IMG` has not been done yet; the OV f16 export already matches
  torch fp32 open-loop (max \|diff\| 2.6e-2), so it serves as the baseline here.

## RoboCasa readiness: export and open-loop precision (`RLDX-1.1-FT-ROBOCASA`)

Goal: get the best working OV model before spending time on closed-loop RoboCasa runs.

**Export.** The checkpoint has 3 cameras × 4 frames at 256², a 64-dim state and 832 input tokens (text bucket 64).
It exports at batch 1 with `--hidden-alignment 64` after one source fix. `visual.motion_block` used
`torch.diagonal`, and OpenVINO has no conversion for `aten::diagonal`. `STSSTransformation._convert_global_to_local`
in `rldx/model/modules/backbone/motion.py` now gathers the same window with plain indexing. The new version
matches the old one bit for bit: `torch.equal` on the function for both correlation types and several
shapes, and on the full `forward`. OV CPU f32 vs torch fp32 after export: 1.1e-3.

**Overflow.** Same pattern as LIBERO. The MSAT state-action residual peaks at 73.1k in fp32, above the f16
limit. The /16 rescale is exact (0.0 difference in fp32) and brings the peak down to about 4.6k (this
recipe is superseded by the 1/64 VL-row rescale, see [Precision](#precision)). The next-largest activations are in text layers 14 and 16, at 12.3k. No NaN or inf appeared on any device or precision.

**Fixtures.** 33 real observations recorded from the torch `eager` server, one episode each on
`PnPCounterToCab`, `OpenDrawer`, `TurnOnSinkFaucet`, `CoffeePressButton`, `OpenDoubleDoor` and
`TurnOnStove` (5 of 6 succeeded). They are in `RLDX-1/fixtures/robocasa` (75 MB, untracked; the LIBERO
ones are in `fixtures/libero`). They were recorded by running
`rldx_openvino.py serve --runtime-profile eager --record-dir fixtures/robocasa` (saves every 10th
request) while `rollout_policy.py` drove it; there is no separate recording script. Only `parity` uses
them. To check parity on another machine, copy `fixtures/` there instead of re-recording.

**Thresholds.** These come from what upstream itself ships, measured against the same torch fp32 CPU
reference with shared noise:
- f32 / f16: at most 5e-2 max error, and mean error no worse than torch bf16 (the upstream `compile`/`eager` dtype).
- INT8: no worse than upstream `any:fp8` (W8A8 e4m3) on max error, mean error and cosine.
  `any:fp8` scores 71.4 % vs 73.1 % on RoboCasa. On the 3090 it runs through upstream's portable
  `w8a8_reference` kernel, which uses the same math as `_scaled_mm`.

Normalized action chunk, 33 fixtures:

| Variant | max \|diff\| | mean \|diff\| | min cosine | Threshold | Result |
|---|---|---|---|---|---|
| *torch bf16, RTX 3090 (calibration)* | *2.59e-2* | *3.45e-4* | *0.99989* | | |
| *torch `any:fp8` W8A8, RTX 3090 (calibration)* | *1.34e-1* | *1.09e-3* | *0.99698* | | |
| OV f32, CPU | 3.05e-3 | 2.2e-5 | 1.00000 | f16 bar | PASS |
| OV f16, B70 | 2.77e-2 | 2.0e-4 | 0.99987 | f16 bar | PASS |
| OV INT8 `int8_sym`, B70 | 1.50e-1 | 1.33e-3 | 0.99707 | `any:fp8` | FAIL (slightly worse than fp8) |
| OV INT8 `int8_sym`, dynamic activation quantization off | 1.29e-1 | 1.17e-3 | 0.99735 | `any:fp8` | FAIL (mean) |
| OV INT8 `int8_sym`, action model kept f16 | 1.37e-1 | 1.08e-3 | 0.99691 | `any:fp8` | FAIL |
| OV INT8 `int8_sym`, vision kept f16 | 1.89e-1 | 1.29e-3 | 0.99682 | `any:fp8` | FAIL |
| OV INT8 `int8_sym`, text kept f16 | 7.36e-2 | 8.6e-4 | 0.99891 | `any:fp8` | PASS |
| **OV INT8 `int8_asym`, B70** | **6.64e-2** | **9.2e-4** | **0.99919** | `any:fp8` | **PASS** |

These rows were measured on the 1/16 IRs (2026-11-18). Parity has not been re-run on the current
VL-row IRs in `exports/`.

The largest decoded error is always `end_effector_position`. For `int8_asym` the decoded max errors are
position 6.6e-2, rotation below 4.5e-2 and gripper below 6e-3.

INT8 error mostly comes from weights, not activations: turning off dynamic activation quantization barely
helps. The error is spread across the model, with the text backbone contributing most. Asymmetric
per-channel weights fix it without keeping anything in f16, and land inside the `any:fp8` drift on all
three metrics. They still miss the 5e-2 absolute bar.

Latency, `get_action` median, batch 1, 2 × 50 calls after 10 warm-up calls, OV inference precision
f16, on the Arc Pro B70 (discrete) and the Arc B390 (integrated GPU of a Core Ultra X7 358H, 30 GB
shared RAM, NUC). The B70 `bench` columns are the current reports in
`RLDX-1/results/ov_bench/robocasa_bench_<ir>.json`: VL-row IRs, blank observation (2026-11-20). The
earlier 1/16 IRs gave 107.3 / 86.7 / 89.6 ms on a recorded observation, so neither the rescale recipe
nor the input content changes the timing, and `bench` needs no fixture. The B390 and `benchmark_app`
columns were measured on the 1/16 IRs. The same command measures every IR; quantized IRs carry their
compression mode in `rldx_openvino.json`.

The `benchmark_app` column is OpenVINO's `benchmark_app` on the B70, with the Python host code left out:
median of 100 iterations, `-hint latency -nireq 1`, f16 inference precision, fed the real inputs of
RoboCasa fixture `000000`. Logs and JSON reports are in `RLDX-1/results/ov_bench/benchmark_app/<ir>/`.

| IR | B70 get_action (ms) | B70 model (ms) | B70 `benchmark_app` (ms) | B390 get_action (ms) | B390 model (ms) | size |
|---|---|---|---|---|---|---|
| f16 | 106.8 | 105.3 | 104.5 | 395.1 | 393.6 | 12 GB |
| INT8 `int8_sym` | 86.5 (-19 %) | 84.8 | 83.6 (-20 %) | 279.0 (-29 %) | 277.5 | 5.7 GB |
| **INT8 `int8_asym`** | **89.1 (-17 %)** | **87.6** | **86.3 (-17 %)** | **290.7 (-26 %)** | **289.2** | 5.7 GB |

The B390 is about 3.3 to 3.7 times slower than the B70. It shares system memory bandwidth, and the
model is bandwidth-bound, so INT8 weights save more there than on the B70.

The `benchmark_app` median is 1 to 2 ms below the `bench` model time, which also counts copying inputs
and outputs through the Python API. Its spread is under ±1 ms (min / max: f16 103.5 / 105.2, sym
83.0 / 84.1, asym 86.0 / 86.9). It also reports first inference (137, 140, 157 ms) and B70 compile
time (26.3, 15.6, 15.9 s). Notes for repeating it:
- Do not let `benchmark_app` fill inputs with random data. Random values in `input_ids`,
  `position_ids` and `vision_layout` index out of range. Dump one real feed to `.npy` files with
  `physical-ai-studio/tmp_scripts/dump_ov_bench_inputs.py <export> <fixture> <out_dir>`, which prints the
  `-i` mapping on its last line.
- Pass `-iop position_ids:i64`. `benchmark_app` takes the 3-D `position_ids` for an image and expects u8.
- Ignore the reported FPS. It counts the 12 camera frames as a batch of 12.

```bash
MAP=$(.venv/bin/python ../physical-ai-studio/tmp_scripts/dump_ov_bench_inputs.py \
    exports/rldx11_robocasa_ov_a64 fixtures/robocasa/000000 results/ov_bench/inputs | tail -1)
for d in rldx11_robocasa_ov_a64 rldx11_robocasa_ov_a64_int8 rldx11_robocasa_ov_a64_int8asym; do
  .venv/bin/benchmark_app -m exports/$d/rldx.xml -d GPU.0 -infer_precision f16 -hint latency \
      -nireq 1 -niter 100 -i "$MAP" -iop position_ids:i64 \
      -report_type no_counters -json_stats -report_folder results/ov_bench/benchmark_app/$d
done
```

Choice for the RoboCasa runs: **f16** (`exports/rldx11_robocasa_ov_a64`) and **INT8 asym**
(`exports/rldx11_robocasa_ov_a64_int8asym`). Asym costs about 3 ms over sym and is the only fully
quantized IR within upstream's fp8 drift.

```bash
cd ~/git/RLDX-1; S=run_scripts/export/rldx_openvino.py; F=fixtures/robocasa
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-ROBOCASA \
    --hidden-alignment 64 --output exports/rldx11_robocasa_ov_a64
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a64 \
    --output exports/rldx11_robocasa_ov_a64_int8 --mode int8_sym
.venv/bin/python $S quantize --export-dir exports/rldx11_robocasa_ov_a64 \
    --output exports/rldx11_robocasa_ov_a64_int8asym --mode int8_asym
# fp32 CPU reference is cached; torch candidates calibrate the bar
.venv/bin/python $S parity --export-dir exports/rldx11_robocasa_ov_a64 --fixtures $F \
    --ref-device cpu --ref-dtype fp32 --ref-cache fixtures/rldx11_robocasa_ref_fp32.npz \
    --torch-candidates cuda:bf16 cuda:bf16:any:fp8 --ov-devices CPU GPU.0
# Latency: run once per IR (f16, int8, int8asym)
for d in rldx11_robocasa_ov_a64 rldx11_robocasa_ov_a64_int8 rldx11_robocasa_ov_a64_int8asym; do
  .venv/bin/python $S bench --backend openvino --export-dir exports/$d --ov-device GPU.0 \
      --ov-precision f16 --iters 50 \
      --report results/ov_bench/robocasa_bench_$d.json
done
```

## RoboCasa success rate (OV on the B70)

**Where upstream's Thor numbers come from.** In `docs/optimization.md`, the success-rate column is RoboCasa
kitchen, scored by `run_scripts/eval/robocasa_kitchen/eval_robocasa.sh` (the launcher `docs/evaluation.md`
names). The footnote gives the conditions: 24 tasks × 5 scene layouts × 10 episodes, seeds 42 to 46, at
most 720 steps (1,000 for `OpenDoubleDoor`), served on Thor, mean of 2 runs. That launcher starts
`rldx/eval/run_rldx_server.py` without `--runtime-profile`, so it always measures `compile`. The
`any:fp8` and nvfp4 rows needed the server started with `--runtime-profile <preset>`, and the repo does
not contain that variant. The launcher also runs 5 environments per process and needs CUDA; it cannot
serve an OV export.

**OV runner.** `run_scripts/export/eval_robocasa_openvino.sh` is the RoboCasa counterpart of
`eval_libero_openvino.sh`. Upstream `eval_robocasa.sh` is untouched. The OV runner:
- starts one `rldx_openvino.py serve --backend openvino` server on the export, then runs
  `rldx/eval/rollout_policy.py` from the RoboCasa venv;
- reads the 24 task names from upstream `eval_robocasa.sh` and uses its protocol: seed 42, 16 actions
  per call, 720 / 1000 steps, 5-lane seed layout;
- runs each lane at batch 1 (`--n_envs 1 --env_layout 5 --env_idx_offset 0..4`), which matches the
  batch-1 export. This is the mode upstream's swap chain re-runs with, so it selects the same 1,200
  scenes, and it cannot hit the camera-view swap. No swap chain is needed;
- runs up to `MAX_PARALLEL` tasks at once against the one server, with a task's 5 lanes in turn because
  they share a results CSV;
- writes `manifest.json` and refuses to resume a directory made with another export, device,
  precision or protocol;
- prints `[progress]` lines while running and a per-task table at the end (`summary.csv`), counted
  from the episode videos as upstream does.

| Variable | Default | Meaning |
|---|---|---|
| `N_EPISODES` | 50 | Episodes per task, a multiple of 5 (one fifth per lane) |
| `TASKS` | all 24 | Comma-separated task subset |
| `TASK_LIMIT` | all | Keep the first n tasks of the list |
| `OV_PRECISION` | device default (f16 on GPU) | OV inference precision hint |
| `MAX_PARALLEL` (4th argument) | 4 | Tasks in flight against the one server |

**Setup on a fresh machine:** see
[RoboCasa closed loop on a fresh machine](#robocasa-closed-loop-on-a-fresh-machine).

Partial runs are a prefix of the full run. Episode seeds are `(42 + lane) × 100000 + episode`, so
`N_EPISODES=10` runs episodes 0 and 1 of every lane. Running the same `RUN_NAME` again with a larger
`N_EPISODES` resumes and adds only the missing episodes.

```bash
cd ~/git/RLDX-1
R=run_scripts/export/eval_robocasa_openvino.sh
# Quick check: 2 tasks x 5 episodes (1 per lane), about 6 min on the B70
N_EPISODES=5 TASKS=OpenDrawer,TurnOnStove bash $R rldx11_ov_int8asym_smoke \
    exports/rldx11_robocasa_ov_a64_int8asym GPU.0 2
# Small scale: all 24 tasks x 10 episodes (240 episodes), roughly 1 to 1.5 h at MAX_PARALLEL=4
N_EPISODES=10 bash $R rldx11_ov_int8asym exports/rldx11_robocasa_ov_a64_int8asym GPU.0
# Full protocol (24 x 50 = 1,200 episodes). Use a new RUN_NAME: rldx11_ov_int8asym holds the 1/16 IR's
# 10-episode run, and the RoboCasa manifest does not record vl_row_scale, so a resume would mix IRs
N_EPISODES=50 bash $R rldx11_ov_int8asym_vl64 exports/rldx11_robocasa_ov_a64_int8asym GPU.0
# Same for f16
N_EPISODES=50 bash $R rldx11_ov_f16 exports/rldx11_robocasa_ov_a64 GPU.0
```

Outputs go to `output_final/robocasa/<RUN_NAME>/`: per-task videos, `simulation_results.csv`,
`eval.log`, plus `server.log`, `manifest.json` and `summary.csv` at the top.

The quick check ran end to end with the INT8 asym export. The latest run (2026-11-20, VL-row IR, in
`output_final/robocasa/rldx11_ov_int8asym_smoke/`) gave `OpenDrawer` 5/5, `TurnOnStove` 2/5, 7/10
pooled, no server errors. The first run on the 1/16 IR gave 8/10 (`TurnOnStove` 3/5). Lanes 0 to 4 produced `env00` to `env04`, as upstream's layout does. Ten
episodes are too few to compare with the 72.3 % upstream reports for this checkpoint.

For a torch baseline, use the upstream launcher unchanged:
`N_GPUS=1 bash run_scripts/eval/robocasa_kitchen/eval_robocasa.sh RLWRLD/RLDX-1.1-FT-ROBOCASA` (`compile`, 5
environments per process, then its swap chain). `N_EPISODES` and `TASK_LIMIT` work the same way for
smoke runs. The full run is in
[torch bf16 `compile`](#result-torch-bf16-compile-full-protocol-24-tasks--50-episodes).

### Result: INT8 sym, full protocol (24 tasks × 50 episodes)

```bash
N_EPISODES=50 bash $R rldx11_ov_a128_opt_int8sym exports/rldx11_robocasa_ov_a128_opt_int8sym GPU.0
```

Export `exports/rldx11_robocasa_ov_a128_opt_int8sym` (`int8_sym`, `vl_row_scale` 1/64,
`--hidden-alignment 128`, export optimizations) on the B70 (`GPU.0`) of this machine, served by the
OpenVINO source build `2abe4c9` with Chon-Ming's plugin patches: the 71.8 ms configuration of
[RoboCasa export optimizations](#robocasa-export-optimizations-from-chon-ming-2026-12-01). f16 inference
precision (device default), seed 42, 5 lanes × 10 episodes per task, 16 actions per call, 720 steps
(1,000 for `OpenDoubleDoor`), `MAX_PARALLEL=4`. Outputs are in
`output_final/robocasa/rldx11_ov_a128_opt_int8sym/`.

| | Value |
|---|---|
| **Success** | **72.75 % (873/1,200)** |
| 95 % binomial interval | about ±2.5 points (70.2 % to 75.3 %) |
| Upstream, same checkpoint (Thor, 1,200 episodes, mean of 2 runs) | 73.1 % `compile` (-0.35 points), 71.4 % `any:fp8` (+1.35 points); README 72.3 % |
| Policy calls | 30,095 (mean 25.1 per episode) |
| Wall time | about 4 h 42 min (2026-12-03, 18:36 to 23:18) |
| Server errors | none (no error, traceback, NaN or inf in `server.log`) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| INT8 sym vs upstream `compile` (73.1 %) | -0.35 points | 0.19 | 0.85 |
| INT8 sym vs upstream `any:fp8` (71.4 %) | +1.35 points | 0.74 | 0.46 |

The fastest B70 configuration in this report reproduces upstream on the full protocol. 72.75 % is
0.35 points below `compile` and above `any:fp8`; all three upstream numbers are inside the interval.
INT8 sym failed the `any:fp8` open-loop bar on the 1/16 IR (1.50e-1 max); its parity on this IR has not
been checked, but closed loop shows no loss.

By task family:

| Family | Tasks | INT8 sym |
|---|---|---|
| Drawer (open/close) | 2 | 94.0 % (94/100) |
| Sink (faucet on/off, spout) | 3 | 94.0 % (141/150) |
| Microwave (on/off) | 2 | 91.0 % (91/100) |
| Doors (open/close, single/double) | 4 | 87.5 % (175/200) |
| Coffee (setup mug, serve mug, press button) | 3 | 76.7 % (115/150) |
| Pick and place | 8 | 54.75 % (219/400) |
| Stove (on/off) | 2 | 38.0 % (38/100) |

Per task, sorted by INT8 sym success. Mean policy calls over all episodes and over successful ones; the
limit is 45 calls, or 63 for `OpenDoubleDoor`:

| Task | INT8 sym | Rate | Mean calls (all / success) |
|---|---|---|---|
| CloseDrawer | 50/50 | 100 % | 12.2 / 12.2 |
| CloseSingleDoor | 50/50 | 100 % | 17.2 / 17.2 |
| CoffeePressButton | 49/50 | 98 % | 8.5 / 7.7 |
| TurnOffMicrowave | 49/50 | 98 % | 14.6 / 14.0 |
| TurnOnSinkFaucet | 48/50 | 96 % | 16.4 / 15.2 |
| TurnOffSinkFaucet | 47/50 | 94 % | 14.2 / 12.2 |
| TurnSinkSpout | 46/50 | 92 % | 11.2 / 8.2 |
| OpenDoubleDoor | 44/50 | 88 % | 46.7 / 44.5 |
| OpenDrawer | 44/50 | 88 % | 17.3 / 13.5 |
| CloseDoubleDoor | 43/50 | 86 % | 27.4 / 24.6 |
| TurnOnMicrowave | 42/50 | 84 % | 18.9 / 14.0 |
| CoffeeServeMug | 40/50 | 80 % | 26.0 / 21.3 |
| PnPSinkToCounter | 39/50 | 78 % | 22.8 / 16.6 |
| OpenSingleDoor | 38/50 | 76 % | 24.1 / 17.4 |
| PnPCounterToSink | 36/50 | 72 % | 30.3 / 24.6 |
| PnPCounterToStove | 33/50 | 66 % | 29.7 / 21.8 |
| PnPStoveToCounter | 31/50 | 62 % | 27.6 / 16.9 |
| PnPCounterToCab | 29/50 | 58 % | 27.8 / 15.3 |
| CoffeeSetupMug | 26/50 | 52 % | 30.2 / 16.6 |
| PnPCabToCounter | 22/50 | 44 % | 35.5 / 23.3 |
| TurnOnStove | 22/50 | 44 % | 31.1 / 13.3 |
| PnPMicrowaveToCounter | 17/50 | 34 % | 36.6 / 20.4 |
| TurnOffStove | 16/50 | 32 % | 35.1 / 14.0 |
| PnPCounterToMicrowave | 12/50 | 24 % | 40.6 / 26.8 |

Observations:
- All 327 failures ran to the step limit. No episode ended early, and nothing crashed or errored on the
  server.
- The stove is the weakest family: `TurnOffStove` 32 %, `TurnOnStove` 44 %. A successful stove episode is
  short (about 14 calls), and every failure times out.
- Microwave pick and place is also weak (`PnPCounterToMicrowave` 24 %, `PnPMicrowaveToCounter` 34 %), as is
  `PnPCabToCounter` (44 %). Pick and place overall is 54.75 %.
- Per lane (scene layout seed), success ranges from 163/240 (67.9 %, lane 3) to 190/240 (79.2 %, lane 1).
- This run alone cannot say whether the stove and microwave weakness comes from INT8 or from the
  checkpoint. That needs an f16 or torch run on the same protocol.

### Result: INT8 asym, full protocol (24 tasks × 50 episodes)

> Run on a second machine with a B70. Its outputs are on that machine, not in this checkout.

```bash
N_EPISODES=50 bash $R rldx11_ov_int8asym exports/rldx11_robocasa_ov_a64_int8asym GPU.0
```

Export `exports/rldx11_robocasa_ov_a64_int8asym` (`int8_asym`, `--hidden-alignment 64`, no export
optimizations) on the B70 (`GPU.0`) of a second machine, stock OpenVINO, f16 inference precision (device
default). Same protocol as the INT8 sym run: seed 42, 5 lanes × 10 episodes per task, 16 actions per call,
720 steps (1,000 for `OpenDoubleDoor`), `MAX_PARALLEL=4`. Outputs are in
`output_final/robocasa/rldx11_ov_int8asym/`.

| | Value |
|---|---|
| **Success** | **71.75 % (861/1,200)** |
| 95 % binomial interval | about ±2.5 points (69.2 % to 74.3 %) |
| Upstream, same checkpoint (Thor, 1,200 episodes, mean of 2 runs) | 73.1 % `compile` (-1.35 points), 71.4 % `any:fp8` (+0.35 points); README 72.3 % |
| OV INT8 sym, optimized IR + plugin patches (this machine) | 72.75 % (-1.0 points) |
| Policy calls | 30,560 (mean 25.5 per episode) |
| Wall time | about 4 h 12 min (19:18 to 23:31) |
| Server errors | none (no error or traceback in `server.log` or any `eval.log`) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| INT8 asym vs upstream `compile` (73.1 %) | -1.35 points | 0.74 | 0.46 |
| INT8 asym vs upstream `any:fp8` (71.4 %) | +0.35 points | 0.19 | 0.85 |
| INT8 asym vs OV INT8 sym (72.75 %) | -1.0 points | 0.55 | 0.58 |

INT8 asym also reproduces upstream on the full protocol. 71.75 % falls between upstream's `compile` and
`any:fp8` scores and is closest to `any:fp8`, the W8A8 preset it is meant to match; all three upstream
numbers are inside the interval. Upstream ran 5 environments per process, while the OV runs use batch 1
per lane; both setups use the same 1,200 scenes. Against the INT8 sym run, several things change at once
(asym weights, no export optimizations, alignment 64, no plugin patches, and a different machine), so the
1-point gap cannot be attributed to any one of them; together they cost no measurable accuracy.

By task family:

| Family | Tasks | INT8 asym | INT8 sym |
|---|---|---|---|
| Drawer (open/close) | 2 | 95.0 % (95/100) | 94.0 % |
| Sink (faucet on/off, spout) | 3 | 94.7 % (142/150) | 94.0 % |
| Microwave (on/off) | 2 | 90.0 % (90/100) | 91.0 % |
| Doors (open/close, single/double) | 4 | 85.5 % (171/200) | 87.5 % |
| Coffee (setup mug, serve mug, press button) | 3 | 74.7 % (112/150) | 76.7 % |
| Pick and place | 8 | 55.0 % (220/400) | 54.75 % |
| Stove (on/off) | 2 | 31.0 % (31/100) | 38.0 % |

Per task, sorted by INT8 asym success. Mean policy calls over all episodes and over successful ones; the
limit is 45 calls, or 63 for `OpenDoubleDoor`:

| Task | INT8 asym | Rate | Mean calls (all / success) | INT8 sym |
|---|---|---|---|---|
| CloseDrawer | 50/50 | 100 % | 12.1 / 12.1 | 50/50 |
| TurnOffMicrowave | 50/50 | 100 % | 14.8 / 14.8 | 49/50 |
| CloseSingleDoor | 49/50 | 98 % | 16.9 / 16.3 | 50/50 |
| CoffeePressButton | 49/50 | 98 % | 8.8 / 8.1 | 49/50 |
| TurnSinkSpout | 49/50 | 98 % | 9.3 / 8.6 | 46/50 |
| TurnOffSinkFaucet | 47/50 | 94 % | 15.4 / 13.5 | 47/50 |
| TurnOnSinkFaucet | 46/50 | 92 % | 17.8 / 15.4 | 48/50 |
| OpenDrawer | 45/50 | 90 % | 16.6 / 13.5 | 44/50 |
| CloseDoubleDoor | 44/50 | 88 % | 26.8 / 24.3 | 43/50 |
| CoffeeServeMug | 42/50 | 84 % | 24.4 / 20.5 | 40/50 |
| PnPCounterToSink | 42/50 | 84 % | 28.9 / 25.9 | 36/50 |
| OpenDoubleDoor | 40/50 | 80 % | 48.0 / 44.2 | 44/50 |
| TurnOnMicrowave | 40/50 | 80 % | 21.2 / 15.2 | 42/50 |
| OpenSingleDoor | 38/50 | 76 % | 23.4 / 16.6 | 38/50 |
| PnPSinkToCounter | 37/50 | 74 % | 24.1 / 16.8 | 39/50 |
| PnPStoveToCounter | 34/50 | 68 % | 25.9 / 17.0 | 31/50 |
| PnPCounterToCab | 28/50 | 56 % | 28.3 / 15.2 | 29/50 |
| PnPCounterToStove | 26/50 | 52 % | 33.3 / 22.5 | 33/50 |
| CoffeeSetupMug | 21/50 | 42 % | 33.0 / 16.5 | 26/50 |
| PnPCabToCounter | 19/50 | 38 % | 35.6 / 20.3 | 22/50 |
| TurnOnStove | 19/50 | 38 % | 33.5 / 14.7 | 22/50 |
| PnPMicrowaveToCounter | 18/50 | 36 % | 36.0 / 20.1 | 17/50 |
| PnPCounterToMicrowave | 16/50 | 32 % | 39.4 / 27.6 | 12/50 |
| TurnOffStove | 12/50 | 24 % | 37.6 / 14.1 | 16/50 |

Observations:
- All 339 failures ran to the step limit. No episode ended early, and nothing crashed or errored on the
  server.
- The weak tasks are the same as for INT8 sym: the stove (`TurnOffStove` 24 %, `TurnOnStove` 38 %),
  microwave pick and place (`PnPCounterToMicrowave` 32 %, `PnPMicrowaveToCounter` 36 %) and
  `PnPCabToCounter` (38 %). Two different INT8 IRs agree on them, which points at the checkpoint; an f16 or
  torch run on the same protocol is still needed to confirm.
- Per task, asym is above sym on 9 tasks, equal on 4 and below on 11. The largest gaps go both ways
  (`PnPCounterToStove` -7, `CoffeeSetupMug` -5, `PnPCounterToSink` +6), within the per-task noise (n=50,
  about ±13 points). Every family is within 2 points of INT8 sym except the stove (-7 points, n=100).
- Per lane (scene layout seed), success ranges from 166/240 (69.2 %, lane 3) to 177/240 (73.8 %, lane 2).
  Lane 3 is also the hardest for INT8 sym (67.9 %).
- Episodes 0 and 1 of every lane use the same seeds as an earlier 10-episode run. Here they scored 182/240
  (75.8 %), against 175/240 (72.9 %) then, with the same export, seeds and protocol. So the closed loop
  is not bit-reproducible across runs. Differences of a few points between runs are expected.

### Result: INT8 sym on the `c9a0929` build, full protocol (24 tasks × 50 episodes)

```bash
N_EPISODES=50 bash $R rldx11_ov_int8sym_opt exports/rldx11_robocasa_ov_opt_a128_int8sym GPU.0
```

Export `exports/rldx11_robocasa_ov_opt_a128_int8sym` (`int8_sym`, `vl_row_scale` 1/64,
`--hidden-alignment 128`, export optimizations and the vision-attention layout fix, commit `88578f2`) on the
B70 (`GPU.0`) of this machine, served by OpenVINO `2027.0.0-24246-c9a09296d2a` (`c9a0929` + Chon-Ming's 9
patches): the 67.1 ms configuration of
[Measured on our B70](#chon-mings-workspace-update-2026-12-09). Same protocol as the other RoboCasa runs: f16
inference precision (device default), seed 42, 5 lanes × 10 episodes per task, 16 actions per call, 720
steps (1,000 for `OpenDoubleDoor`), `MAX_PARALLEL=4`. Outputs are in
`output_final/robocasa/rldx11_ov_int8sym_opt/`.

| | Value |
|---|---|
| **Success** | **73.25 % (879/1,200)** |
| 95 % binomial interval | about ±2.5 points (70.7 % to 75.8 %) |
| Upstream, same checkpoint (Thor, 1,200 episodes, mean of 2 runs) | 73.1 % `compile` (+0.15 points), 71.4 % `any:fp8` (+1.85 points); README 72.3 % |
| OV INT8 sym, old IR + old patches (`2abe4c9`, this machine) | 72.75 % (+0.5 points) |
| OV INT8 asym, unoptimized IR, stock OpenVINO (second machine) | 71.75 % (+1.5 points) |
| Chon-Ming, INT8 sym on the B390 (`ptl-test`) | 71.4 % (+1.85 points) |
| Policy calls | 29,682 (mean 24.7 per episode) |
| Wall time | about 3 h 28 min (2026-12-11, 15:59 to 19:27) |
| Server errors | none (no error or traceback in `server.log` or any of the 24 `eval.log`) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| vs upstream `compile` (73.1 %) | +0.15 points | 0.08 | 0.93 |
| vs upstream `any:fp8` (71.4 %) | +1.85 points | 1.01 | 0.31 |
| vs OV INT8 sym, old IR + old patches (72.75 %) | +0.5 points | 0.28 | 0.78 |
| vs OV INT8 asym (71.75 %) | +1.5 points | 0.82 | 0.41 |

The fastest configuration so far (67.1 ms on the B70) matches upstream `compile` on the full protocol. The new
plugin patches change INT8 numerics (the SwiGLU DynamicQuantize fusion, 0007), and the layout fix changes the
graph; neither costs measurable accuracy. Open-loop parity of this IR is still not measured.

The wall time is 1 h 14 min shorter than the old INT8 sym run (4 h 42 min) with about the same number of
calls. The 4.7 ms per call saved accounts for about 2.5 min of that; the rest is simulator and host load.

By task family:

| Family | Tasks | INT8 sym, `c9a0929` | INT8 sym, `2abe4c9` | INT8 asym |
|---|---|---|---|---|
| Drawer (open/close) | 2 | 95.0 % (95/100) | 94.0 % | 95.0 % |
| Sink (faucet on/off, spout) | 3 | 97.3 % (146/150) | 94.0 % | 94.7 % |
| Microwave (on/off) | 2 | 92.0 % (92/100) | 91.0 % | 90.0 % |
| Doors (open/close, single/double) | 4 | 90.5 % (181/200) | 87.5 % | 85.5 % |
| Coffee (setup mug, serve mug, press button) | 3 | 76.0 % (114/150) | 76.7 % | 74.7 % |
| Pick and place | 8 | 53.75 % (215/400) | 54.75 % | 55.0 % |
| Stove (on/off) | 2 | 36.0 % (36/100) | 38.0 % | 31.0 % |

Per task, sorted by success on the `c9a0929` build. Mean policy calls over all episodes and over successful
ones; the limit is 45 calls, or 63 for `OpenDoubleDoor`:

| Task | INT8 sym, `c9a0929` | Rate | Mean calls (all / success) | INT8 sym, `2abe4c9` | INT8 asym |
|---|---|---|---|---|---|
| CloseDrawer | 50/50 | 100 % | 12.3 / 12.3 | 50/50 | 50/50 |
| TurnOffMicrowave | 50/50 | 100 % | 14.1 / 14.1 | 49/50 | 50/50 |
| TurnOnSinkFaucet | 50/50 | 100 % | 15.3 / 15.3 | 48/50 | 46/50 |
| CloseSingleDoor | 49/50 | 98 % | 16.8 / 16.2 | 50/50 | 49/50 |
| CoffeePressButton | 49/50 | 98 % | 8.4 / 7.7 | 49/50 | 49/50 |
| TurnSinkSpout | 49/50 | 98 % | 9.4 / 8.6 | 46/50 | 49/50 |
| CloseDoubleDoor | 47/50 | 94 % | 25.6 / 24.3 | 43/50 | 44/50 |
| OpenDoubleDoor | 47/50 | 94 % | 45.1 / 43.9 | 44/50 | 40/50 |
| TurnOffSinkFaucet | 47/50 | 94 % | 14.0 / 12.0 | 47/50 | 47/50 |
| OpenDrawer | 45/50 | 90 % | 16.7 / 13.5 | 44/50 | 45/50 |
| TurnOnMicrowave | 42/50 | 84 % | 19.3 / 14.5 | 42/50 | 40/50 |
| CoffeeServeMug | 40/50 | 80 % | 25.8 / 21.1 | 40/50 | 42/50 |
| PnPCounterToSink | 40/50 | 80 % | 28.8 / 24.8 | 36/50 | 42/50 |
| OpenSingleDoor | 38/50 | 76 % | 23.3 / 16.4 | 38/50 | 38/50 |
| PnPSinkToCounter | 37/50 | 74 % | 23.7 / 16.3 | 39/50 | 37/50 |
| PnPStoveToCounter | 35/50 | 70 % | 25.2 / 16.8 | 31/50 | 34/50 |
| PnPCounterToCab | 30/50 | 60 % | 27.5 / 15.8 | 29/50 | 28/50 |
| CoffeeSetupMug | 25/50 | 50 % | 30.3 / 15.7 | 26/50 | 21/50 |
| PnPCounterToStove | 23/50 | 46 % | 34.5 / 22.1 | 33/50 | 26/50 |
| PnPCabToCounter | 22/50 | 44 % | 33.3 / 18.4 | 22/50 | 19/50 |
| TurnOnStove | 20/50 | 40 % | 32.0 / 12.6 | 22/50 | 19/50 |
| TurnOffStove | 16/50 | 32 % | 34.1 / 10.9 | 16/50 | 12/50 |
| PnPCounterToMicrowave | 14/50 | 28 % | 40.1 / 27.4 | 12/50 | 16/50 |
| PnPMicrowaveToCounter | 14/50 | 28 % | 38.1 / 20.2 | 17/50 | 18/50 |

Observations:
- All 321 failures ran to the step limit. No episode ended early, and nothing crashed or errored on the
  server.
- The weak tasks are the same as in the two earlier runs: the stove (`TurnOffStove` 32 %, `TurnOnStove`
  40 %), microwave pick and place (28 % both ways) and `PnPCabToCounter` (44 %). Three INT8 runs on two
  OpenVINO builds and two machines agree, which points further at the checkpoint. The f16 run below has
  the same weak tasks, which confirms it.
- Against the old INT8 sym run, the new one is above on 10 tasks, equal on 8 and below on 6. The largest
  gap is `PnPCounterToStove` (33 → 23, p ≈ 0.04 on its own, not significant over 24 tasks; INT8 asym had
  26). The rest are within 4 episodes. Doors (+3 points) and sink (+3.3 points) gain most at family level.
- Per lane (scene layout seed), success ranges from 167/240 (69.6 %, lane 3) to 187/240 (77.9 %, lane 1).
  Lane 3 is the hardest and lane 1 the easiest in both INT8 sym runs.
- Episodes 0 and 1 of every lane scored 177/240 (73.75 %), against 175/240 and 182/240 in the INT8 asym
  runs on the same seeds.

### Result: f16 on the `c9a0929` build, full protocol (24 tasks × 50 episodes)

> Run on the B70 of another host (`fst-System-Product-Name`, checkout `~/RLDX-1`, `dev-1.1` at `136c1cc`).
> Its outputs are on that host.

```bash
N_EPISODES=50 bash $R rldx11_ov_f16 exports/rldx11_robocasa_ov_a128_opt GPU.0
```

Export `exports/rldx11_robocasa_ov_a128_opt` (FP16 weights, `vl_row_scale` 1/64, `--hidden-alignment 128`,
`split_vision_qkv`, export optimizations and the vision-attention layout fix; exported 2026-12-18 from
`136c1cc`) on the B70 (`GPU.0`), served by OpenVINO `2027.0.0-24246-c9a09296d2a` (`c9a0929` + Chon-Ming's 9
patches, wheel installed in the venv). This is the f16 counterpart of the 73.25 % INT8 sym run above: same
export code and build. On an f16 IR the patches that act are the scatter kernel and the `sdpa_ocl` base; the
DynamicQuantize fusions apply to INT8 only. Same protocol as the other RoboCasa runs: f16 inference precision
(device default), seed 42, 5 lanes × 10 episodes per task, 16 actions per call, 720 steps (1,000 for
`OpenDoubleDoor`), `MAX_PARALLEL=4`. Outputs are in `output_final/robocasa/rldx11_ov_f16/`.

| | Value |
|---|---|
| **Success** | **71.6 % (859/1,200)** |
| 95 % binomial interval | about ±2.5 points (69.0 % to 74.1 %) |
| Upstream, same checkpoint (Thor, 1,200 episodes, mean of 2 runs) | 73.1 % `compile` (-1.5 points), 71.4 % `any:fp8` (+0.2 points); README 72.3 % |
| OV INT8 sym, same build, layout-fix IR (main B70 machine) | 73.25 % (-1.65 points) |
| OV INT8 sym, old IR + old patches (`2abe4c9`, main B70 machine) | 72.75 % (-1.15 points) |
| OV INT8 asym, unoptimized IR, stock OpenVINO (second machine) | 71.75 % (-0.15 points) |
| Policy calls | 30,593 (mean 25.5 per episode) |
| Wall time | about 4 h 14 min (2026-12-18, 19:21 to 23:35) |
| Server errors | none (no error or traceback in `server.log` or any of the 24 `eval.log`) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| vs upstream `compile` (73.1 %) | -1.5 points | 0.83 | 0.41 |
| vs upstream `any:fp8` (71.4 %) | +0.2 points | 0.10 | 0.92 |
| vs OV INT8 sym, same build (73.25 %) | -1.65 points | 0.91 | 0.36 |
| vs OV INT8 sym, old IR + old patches (72.75 %) | -1.15 points | 0.64 | 0.52 |
| vs OV INT8 asym (71.75 %) | -0.15 points | 0.09 | 0.93 |

f16 lands between upstream's `compile` and `any:fp8` scores, like the INT8 runs, and no gap is significant.
It is not above any of the three INT8 runs, so INT8 (sym or asym) costs no measurable closed-loop accuracy
on RoboCasa. The f16 and INT8 sym runs are on different hosts, so a small host effect cannot be ruled out.
The latency of this f16 IR on the `c9a0929` build is not measured yet (stock 2026.4.1, before the layout
fix: 97.6 ms on the B70).

By task family:

| Family | Tasks | f16, `c9a0929` | INT8 sym, `c9a0929` | INT8 sym, `2abe4c9` | INT8 asym |
|---|---|---|---|---|---|
| Drawer (open/close) | 2 | 92.0 % (92/100) | 95.0 % | 94.0 % | 95.0 % |
| Sink (faucet on/off, spout) | 3 | 94.7 % (142/150) | 97.3 % | 94.0 % | 94.7 % |
| Microwave (on/off) | 2 | 92.0 % (92/100) | 92.0 % | 91.0 % | 90.0 % |
| Doors (open/close, single/double) | 4 | 85.0 % (170/200) | 90.5 % | 87.5 % | 85.5 % |
| Coffee (setup mug, serve mug, press button) | 3 | 73.3 % (110/150) | 76.0 % | 76.7 % | 74.7 % |
| Pick and place | 8 | 53.25 % (213/400) | 53.75 % | 54.75 % | 55.0 % |
| Stove (on/off) | 2 | 40.0 % (40/100) | 36.0 % | 38.0 % | 31.0 % |

Per task, sorted by f16 success. Mean policy calls over all episodes and over successful ones; the limit is
45 calls, or 63 for `OpenDoubleDoor`:

| Task | f16, `c9a0929` | Rate | Mean calls (all / success) | INT8 sym, `c9a0929` | INT8 sym, `2abe4c9` | INT8 asym |
|---|---|---|---|---|---|---|
| CloseDrawer | 50/50 | 100 % | 12.2 / 12.2 | 50/50 | 50/50 | 50/50 |
| TurnOffMicrowave | 50/50 | 100 % | 15.8 / 15.8 | 50/50 | 49/50 | 50/50 |
| CloseSingleDoor | 49/50 | 98 % | 16.3 / 15.8 | 49/50 | 50/50 | 49/50 |
| CoffeePressButton | 49/50 | 98 % | 8.5 / 7.7 | 49/50 | 49/50 | 49/50 |
| TurnSinkSpout | 49/50 | 98 % | 9.1 / 8.4 | 49/50 | 46/50 | 49/50 |
| TurnOnSinkFaucet | 47/50 | 94 % | 16.9 / 15.1 | 50/50 | 48/50 | 46/50 |
| TurnOffSinkFaucet | 46/50 | 92 % | 14.5 / 11.9 | 47/50 | 47/50 | 47/50 |
| CloseDoubleDoor | 43/50 | 86 % | 27.6 / 24.7 | 47/50 | 43/50 | 44/50 |
| OpenDrawer | 42/50 | 84 % | 18.5 / 13.4 | 45/50 | 44/50 | 45/50 |
| TurnOnMicrowave | 42/50 | 84 % | 20.5 / 15.8 | 42/50 | 42/50 | 40/50 |
| PnPCounterToSink | 41/50 | 82 % | 28.9 / 25.4 | 40/50 | 36/50 | 42/50 |
| OpenDoubleDoor | 40/50 | 80 % | 48.3 / 44.6 | 47/50 | 44/50 | 40/50 |
| CoffeeServeMug | 39/50 | 78 % | 25.8 / 20.4 | 40/50 | 40/50 | 42/50 |
| OpenSingleDoor | 38/50 | 76 % | 24.1 / 17.5 | 38/50 | 38/50 | 38/50 |
| PnPSinkToCounter | 36/50 | 72 % | 24.3 / 16.3 | 37/50 | 39/50 | 37/50 |
| PnPStoveToCounter | 31/50 | 62 % | 27.3 / 16.4 | 35/50 | 31/50 | 34/50 |
| PnPCounterToCab | 30/50 | 60 % | 27.6 / 15.9 | 30/50 | 29/50 | 28/50 |
| PnPCounterToStove | 26/50 | 52 % | 34.1 / 24.1 | 23/50 | 33/50 | 26/50 |
| CoffeeSetupMug | 22/50 | 44 % | 32.2 / 16.0 | 25/50 | 26/50 | 21/50 |
| TurnOnStove | 21/50 | 42 % | 31.5 / 12.9 | 20/50 | 22/50 | 19/50 |
| PnPCabToCounter | 19/50 | 38 % | 35.8 / 20.9 | 22/50 | 22/50 | 19/50 |
| TurnOffStove | 19/50 | 38 % | 34.8 / 18.1 | 16/50 | 16/50 | 12/50 |
| PnPMicrowaveToCounter | 16/50 | 32 % | 37.3 / 21.1 | 14/50 | 17/50 | 18/50 |
| PnPCounterToMicrowave | 14/50 | 28 % | 40.0 / 27.0 | 14/50 | 12/50 | 16/50 |

Observations:
- All 341 failures ran to the step limit. No episode ended early, and nothing crashed or errored on the
  server.
- The weak tasks are the same as in the three INT8 runs: the stove (`TurnOffStove` 38 %, `TurnOnStove`
  42 %), microwave pick and place (`PnPCounterToMicrowave` 28 %, `PnPMicrowaveToCounter` 32 %) and
  `PnPCabToCounter` (38 %). f16 has them too, so they come from the checkpoint, not from INT8. The stove
  family is in fact highest in f16 (40 % vs 31 % to 38 %), well within noise (n=100).
- Against INT8 sym on the same build, f16 is above on 5 tasks, equal on 9 and below on 10. The largest gap
  is `OpenDoubleDoor` (47 → 40); all others are within 4 episodes. At family level, doors differ most
  (85.0 % vs 90.5 %, p ≈ 0.09, n=200); INT8 asym has 85.5 % there.
- Against INT8 asym, f16 is above on 6 tasks, equal on 9 and below on 9 (net -2 episodes). The largest gap
  is `TurnOffStove` (12 → 19); all others are within 3 episodes.
- Per lane (scene layout seed), success ranges from 167/240 (69.6 %, lane 0) to 180/240 (75.0 %, lane 2);
  lane 1 171/240, lane 3 170/240. Unlike the INT8 sym runs, lane 3 is not the hardest and lane 1 not the
  easiest, so that ordering is within run-to-run noise.
- Episodes 0 and 1 of every lane scored 180/240 (75.0 %), against 175, 182 (INT8 asym) and 177 (INT8 sym,
  `c9a0929`) on the same seeds.

### Result: torch bf16 `compile`, full protocol (24 tasks × 50 episodes)

```bash
N_GPUS=1 CUDA_VISIBLE_DEVICES=0 bash run_scripts/eval/robocasa_kitchen/eval_robocasa.sh RLWRLD/RLDX-1.1-FT-ROBOCASA
```

Upstream launcher unchanged, on host `mclx-78`: 8 shards in turn on one NVIDIA A100-PCIE-40GB, each with its
own `run_rldx_server.py` (default runtime profile `compile`, bf16), 5 environments per process, then the
swap chain. Same protocol and scenes as the OV runs: seed 42, 5 lanes × 10 episodes per task, 16 actions per
call, 720 steps (1,000 for `OpenDoubleDoor`). The noise stream is torch CUDA's, so episodes are comparable by
scene, not bit for bit. Outputs are in `output_final/robocasa/RLWRLD/RLDX-1.1-FT-ROBOCASA/` (`manifest.json`:
commit `f204c22`, dirty tree).

| | Value |
|---|---|
| **Success** | **70.83 % (850/1,200)** |
| 95 % binomial interval | about ±2.6 points (68.3 % to 73.4 %) |
| Upstream, same checkpoint (Thor, 1,200 episodes, mean of 2 runs) | 73.1 % `compile` (-2.27 points), 71.4 % `any:fp8` (-0.57 points); README 72.3 % |
| OV f16, `c9a0929` build | 71.6 % (+0.75 points vs torch) |
| OV INT8 sym, `c9a0929` build | 73.25 % (+2.42 points vs torch) |
| OV INT8 sym, `2abe4c9` build | 72.75 % (+1.92 points vs torch) |
| OV INT8 asym, stock OpenVINO | 71.75 % (+0.92 points vs torch) |
| Swap chain | before: 847/1,200 (70.58 %). Cycle 1 flagged 7 episodes (all failures, camera-view swap), re-ran them at one env: 3 turned into successes (`CloseDoubleDoor` env4 ep2, `CloseSingleDoor` env0 ep9, `PnPCounterToSink` env4 ep4). Cycle 2 flagged none |
| Policy calls | 30,709 (mean 25.6 per episode) |
| Wall time | about 8 h (2026-12-20 22:33, first episode, to 2026-12-21 06:34, chain complete), shards in turn |
| Server errors | none (no error, traceback or NaN in any `eval.log` or shard log) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| torch bf16 vs upstream `compile` (73.1 %) | -2.27 points | 1.24 | 0.22 |
| torch bf16 vs upstream `any:fp8` (71.4 %) | -0.57 points | 0.31 | 0.76 |
| OV f16, `c9a0929` vs torch bf16 | +0.75 points | 0.41 | 0.68 |
| OV INT8 sym, `c9a0929` vs torch bf16 | +2.42 points | 1.32 | 0.19 |
| OV INT8 sym, `2abe4c9` vs torch bf16 | +1.92 points | 1.04 | 0.30 |
| OV INT8 asym vs torch bf16 | +0.92 points | 0.50 | 0.62 |

Our torch bf16 baseline is below upstream's 73.1 % and below all four OV runs, and no gap is significant.
As on GR-1 (torch 58.5 % vs upstream 60.3 %), our own torch run lands under upstream's number by about as
much as the OV runs do, so the 0 to 1.5-point gaps between the OV runs and upstream's 73.1 % are run-to-run
or host variation, not the OV export. On the same 1,200 scenes, OV f16 and INT8 (sym and asym) are at least
as good as torch bf16 `compile`.

The swap chain only concerns this run: upstream runs 5 environments per process, whose concurrent rendering
can swap camera views. The OV runners run each lane at batch 1 and cannot hit it. It changed the score by
3 episodes (0.25 points).

By task family:

| Family | Tasks | torch bf16 | f16, `c9a0929` | INT8 sym, `c9a0929` | INT8 sym, `2abe4c9` | INT8 asym |
|---|---|---|---|---|---|---|
| Drawer (open/close) | 2 | 95.0 % (95/100) | 92.0 % | 95.0 % | 94.0 % | 95.0 % |
| Sink (faucet on/off, spout) | 3 | 96.0 % (144/150) | 94.7 % | 97.3 % | 94.0 % | 94.7 % |
| Microwave (on/off) | 2 | 88.0 % (88/100) | 92.0 % | 92.0 % | 91.0 % | 90.0 % |
| Doors (open/close, single/double) | 4 | 82.0 % (164/200) | 85.0 % | 90.5 % | 87.5 % | 85.5 % |
| Coffee (setup mug, serve mug, press button) | 3 | 71.3 % (107/150) | 73.3 % | 76.0 % | 76.7 % | 74.7 % |
| Pick and place | 8 | 54.0 % (216/400) | 53.25 % | 53.75 % | 54.75 % | 55.0 % |
| Stove (on/off) | 2 | 36.0 % (36/100) | 40.0 % | 36.0 % | 38.0 % | 31.0 % |

Per task, sorted by torch success. Mean policy calls over all episodes and over successful ones; the limit is
45 calls, or 63 for `OpenDoubleDoor`:

| Task | torch bf16 | Rate | Mean calls (all / success) | f16, `c9a0929` | INT8 sym, `c9a0929` | INT8 sym, `2abe4c9` | INT8 asym |
|---|---|---|---|---|---|---|---|
| CloseDrawer | 50/50 | 100 % | 12.2 / 12.2 | 50/50 | 50/50 | 50/50 | 50/50 |
| CloseSingleDoor | 49/50 | 98 % | 16.5 / 15.9 | 49/50 | 49/50 | 50/50 | 49/50 |
| CoffeePressButton | 49/50 | 98 % | 8.5 / 7.7 | 49/50 | 49/50 | 49/50 | 49/50 |
| TurnOffMicrowave | 49/50 | 98 % | 15.0 / 14.4 | 50/50 | 50/50 | 49/50 | 50/50 |
| TurnSinkSpout | 49/50 | 98 % | 9.1 / 8.3 | 49/50 | 49/50 | 46/50 | 49/50 |
| TurnOnSinkFaucet | 48/50 | 96 % | 16.4 / 15.2 | 47/50 | 50/50 | 48/50 | 46/50 |
| TurnOffSinkFaucet | 47/50 | 94 % | 14.1 / 12.1 | 46/50 | 47/50 | 47/50 | 47/50 |
| OpenDrawer | 45/50 | 90 % | 16.7 / 13.6 | 42/50 | 45/50 | 44/50 | 45/50 |
| CloseDoubleDoor | 41/50 | 82 % | 27.9 / 24.2 | 43/50 | 47/50 | 43/50 | 44/50 |
| CoffeeServeMug | 39/50 | 78 % | 26.3 / 21.0 | 39/50 | 40/50 | 40/50 | 42/50 |
| PnPCounterToSink | 39/50 | 78 % | 29.6 / 25.3 | 41/50 | 40/50 | 36/50 | 42/50 |
| TurnOnMicrowave | 39/50 | 78 % | 21.8 / 15.2 | 42/50 | 42/50 | 42/50 | 40/50 |
| OpenDoubleDoor | 38/50 | 76 % | 48.9 / 44.4 | 40/50 | 47/50 | 44/50 | 40/50 |
| PnPSinkToCounter | 38/50 | 76 % | 23.1 / 16.2 | 36/50 | 37/50 | 39/50 | 37/50 |
| OpenSingleDoor | 36/50 | 72 % | 24.2 / 16.1 | 38/50 | 38/50 | 38/50 | 38/50 |
| PnPStoveToCounter | 33/50 | 66 % | 26.7 / 17.2 | 31/50 | 35/50 | 31/50 | 34/50 |
| PnPCounterToCab | 29/50 | 58 % | 29.3 / 17.9 | 30/50 | 30/50 | 29/50 | 28/50 |
| PnPCounterToStove | 28/50 | 56 % | 32.2 / 22.2 | 26/50 | 23/50 | 33/50 | 26/50 |
| PnPCabToCounter | 21/50 | 42 % | 35.0 / 21.2 | 19/50 | 22/50 | 22/50 | 19/50 |
| TurnOnStove | 20/50 | 40 % | 32.1 / 12.7 | 21/50 | 20/50 | 22/50 | 19/50 |
| CoffeeSetupMug | 19/50 | 38 % | 34.1 / 16.3 | 22/50 | 25/50 | 26/50 | 21/50 |
| TurnOffStove | 16/50 | 32 % | 36.8 / 19.3 | 19/50 | 16/50 | 16/50 | 12/50 |
| PnPCounterToMicrowave | 14/50 | 28 % | 40.0 / 27.1 | 14/50 | 14/50 | 12/50 | 16/50 |
| PnPMicrowaveToCounter | 14/50 | 28 % | 37.8 / 19.4 | 16/50 | 14/50 | 17/50 | 18/50 |

Observations:
- All 350 failures ran to the step limit (45 calls, 63 for `OpenDoubleDoor`), as in all four OV runs. No
  episode ended early.
- The weak tasks are the same as in every OV run: the stove (`TurnOffStove` 32 %, `TurnOnStove` 40 %),
  microwave pick and place (28 % both ways), `PnPCabToCounter` (42 %) and `CoffeeSetupMug` (38 %). Torch
  bf16 has them too, which confirms they come from the checkpoint, not from the OV export or INT8.
- Per task, torch is above OV f16 on 7 tasks, equal on 6 and below on 11; against INT8 sym (`c9a0929`)
  above on 2, equal on 10 and below on 12; against INT8 asym above on 7, equal on 6 and below on 11. The
  largest per-task gaps are `OpenDoubleDoor` (38 vs 47) and `CloseDoubleDoor` and `CoffeeSetupMug` (-6 each)
  against INT8 sym (`c9a0929`); against f16 and INT8 asym all are within 4 episodes.
- Doors are the family where torch is lowest (82.0 %, against 85.0 % to 90.5 % for the OV runs). Against
  INT8 sym on `c9a0929` (90.5 %) that is p ≈ 0.01 on its own, not significant over 7 families; against f16
  (85.0 %) p ≈ 0.4. Three of the 7 swap-flagged episodes were door tasks.
- Per lane (scene layout seed), success ranges from 162/240 (67.5 %, lane 3) to 177/240 (73.75 %, lane 1);
  lane 0 172, lane 2 175, lane 4 164. Lane 3 is the hardest here too, as in both INT8 sym runs.
- Episodes 0 and 1 of every lane scored 165/240 (68.75 %), against 175 to 182 for the OV runs on the same
  seeds.

## GR-1 Tabletop (`RLDX-1.1-FT-GR1`): validation plan

Upstream asked for GR-1 tabletop success rates of the f16 and INT8 builds next to a bf16 run on the
same setup: this checkpoint has the largest peak they measured (385k), so it also tests the fix.

**The benchmark.** GR-1 Tabletop is a simulated benchmark: NVIDIA's `robocasa-gr1-tabletop-tasks`
(from GR00T), a GR-1 humanoid with Fourier hands, one ego camera at 256². It has 24 tasks: 18 object
rearrangement and 6 articulated objects. `RLDX-1.1-FT-GR1` is fine-tuned on the GR-1 sets of
`nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim`, embodiment tag `GENERAL_EMBODIMENT`. Upstream
reports **60.3 %** (24 tasks × 50 episodes; README, `run_scripts/eval/gr1_tabletop/README.md`).

**Where upstream's number comes from.** `run_scripts/eval/gr1_tabletop/eval_gr1.sh`:
- 24 tasks split over 8 shards, each with its own `run_rldx_server.py` (`compile`, bf16), one shard
  per card at a time;
- every rollout at `n_envs 1`, seed 42, 5 lanes × 10 episodes per task, 8 actions per call, at most
  720 steps, uniform denoising timesteps;
- the reset protocol (`GR1_PROTOCOL=on`): a 5 s physics settle after reset (a patch to the simulator)
  and a frozen seed manifest that swaps 130 broken scene slots for pre-validated seeds. Results are not
  comparable across the switch;
- score: pooled success over the per-task `simulation_results.csv`.

**OV runner.** `run_scripts/export/eval_gr1_openvino.sh` is the GR-1 counterpart of
`eval_robocasa_openvino.sh`. Upstream `eval_gr1.sh` is untouched. The OV runner:
- starts one `rldx_openvino.py serve --backend openvino` server on the export, then runs
  `rldx/eval/rollout_policy.py` from the GR-1 venv;
- reads the 24 task names from upstream `eval_gr1.sh` and uses its protocol: seed 42, 5 lanes
  (`--n_envs 1 --env_layout 5 --env_idx_offset 0..4`), 8 actions per call, 720 steps;
- turns on the reset protocol the way upstream does (`GR1_PROTOCOL_SEED`, `GR1_RESET_SETTLE_S=5.0`,
  `GR1_EPISODE_SEED_MANIFEST`, `gr1_protocol` on `PYTHONPATH`, on the rollout only), and refuses to run
  if the settle or determinism patch is missing from the submodule;
- uses one server for all tasks instead of 8 shard servers. The scenes are the same, since the seed
  manifest is keyed on lane and episode, not shard. The noise stream differs from upstream anyway
  (OV draws it from the CPU torch RNG), so the comparison is on success rate, not per episode;
- runs up to `MAX_PARALLEL` tasks at once, with a task's 5 lanes in turn;
- writes `manifest.json` (export, compression, `vl_row_scale`, device, precision, protocol, seed
  manifest hash) and refuses to resume a directory made with another setting;
- prints `[progress]` lines from the episode videos, and at the end a per-task table (`summary.csv`)
  and the pooled rate from the task CSVs, as upstream does. It fails if a task did not record
  `N_EPISODES` episodes, and prints how many `[seed-manifest]` substitutions were logged (a full
  50-episode run logs about 130);
- with `RECORD_DIR`, also saves every `RECORD_EVERY`-th observation as a parity fixture.

| Variable | Default | Meaning |
|---|---|---|
| `N_EPISODES` | 50 | Episodes per task, a multiple of 5 (one fifth per lane) |
| `TASKS` | all 24 | Comma-separated subset, with or without the `_GR1ArmsAndWaistFourierHands_Env` suffix |
| `TASK_LIMIT` | all | Keep the first n tasks of the list |
| `OV_PRECISION` | device default (f16 on GPU) | OV inference precision hint |
| `RECORD_DIR` / `RECORD_EVERY` | off / 10 | Save observations as parity fixtures |
| `MAX_PARALLEL` (4th argument) | 4 | Tasks in flight against the one server |

**Setup on a fresh machine:** see
[GR-1 closed loop on a fresh machine](#gr-1-closed-loop-on-a-fresh-machine).

**Steps.**

```bash
cd ~/git/RLDX-1; S=run_scripts/export/rldx_openvino.py; R=run_scripts/export/eval_gr1_openvino.sh
# 1. Export. Check the log: <msat.single.vl_rows> should drop from ~3.85e5 to ~6e3, sa_rows unchanged
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-GR1 --hidden-alignment 64 \
    --output exports/rldx11_gr1_ov_a64
.venv/bin/python $S quantize --export-dir exports/rldx11_gr1_ov_a64 \
    --output exports/rldx11_gr1_ov_a64_int8 --mode int8_sym
.venv/bin/python $S quantize --export-dir exports/rldx11_gr1_ov_a64 \
    --output exports/rldx11_gr1_ov_a64_int8asym --mode int8_asym
# Optional evidence for upstream: without the fix, GPU f16 overflows (expect NaN in parity).
# --no-f16-safe also skips the GPU first-step untie, so a NaN here is not only the rescale's doing.
.venv/bin/python $S export --model-path RLWRLD/RLDX-1.1-FT-GR1 --hidden-alignment 64 \
    --no-f16-safe --output exports/rldx11_gr1_ov_a64_nofix
# 2. Smoke runs (2 tasks x 5 episodes each); the f16 one also records parity fixtures
N_EPISODES=5 TASKS=PnPCanToDrawerClose,PnPCupToDrawerClose RECORD_DIR=fixtures/gr1 \
    bash $R rldx11_gr1_ov_f16_smoke exports/rldx11_gr1_ov_a64 GPU.0 2
for q in int8 int8asym; do
  N_EPISODES=5 TASKS=PnPCanToDrawerClose,PnPCupToDrawerClose \
      bash $R rldx11_gr1_ov_${q}_smoke exports/rldx11_gr1_ov_a64_$q GPU.0 2
done
# 3. Open-loop parity vs torch fp32 CPU (cached), with torch bf16 as the calibration row
.venv/bin/python $S parity --export-dir exports/rldx11_gr1_ov_a64 --fixtures fixtures/gr1 \
    --ref-device cpu --ref-dtype fp32 --ref-cache fixtures/rldx11_gr1_ref_fp32.npz \
    --torch-candidates cuda:bf16 cuda:bf16:any:fp8 --ov-devices CPU GPU.0
.venv/bin/python $S parity --export-dir exports/rldx11_gr1_ov_a64_int8asym --fixtures fixtures/gr1 \
    --ref-device cpu --ref-dtype fp32 --ref-cache fixtures/rldx11_gr1_ref_fp32.npz --ov-devices GPU.0
.venv/bin/python $S parity --export-dir exports/rldx11_gr1_ov_a64_int8 --fixtures fixtures/gr1 \
    --ref-device cpu --ref-dtype fp32 --ref-cache fixtures/rldx11_gr1_ref_fp32.npz --ov-devices GPU.0
# 4. Closed loop, full protocol: OV f16 and INT8 asym on the B70 (INT8 sym too if its parity passes)
N_EPISODES=50 bash $R rldx11_gr1_ov_f16 exports/rldx11_gr1_ov_a64 GPU.0
N_EPISODES=50 bash $R rldx11_gr1_ov_int8asym exports/rldx11_gr1_ov_a64_int8asym GPU.0
# 5. Torch bf16 baseline on the RTX 3090: upstream launcher unchanged (8 shards in turn on one card)
N_GPUS=1 CUDA_VISIBLE_DEVICES=0 bash run_scripts/eval/gr1_tabletop/eval_gr1.sh RLWRLD/RLDX-1.1-FT-GR1
# 6. Latency, as for RoboCasa: bench per IR on the B70 (blank observation is enough; shapes are static)
for d in rldx11_gr1_ov_a64 rldx11_gr1_ov_a64_int8 rldx11_gr1_ov_a64_int8asym; do
  .venv/bin/python $S bench --backend openvino --export-dir exports/$d --ov-device GPU.0 \
      --ov-precision f16 --iters 50 --report results/ov_bench/gr1_bench_$d.json
done
# Torch reference on the 3090, same checkpoint
.venv/bin/python $S bench --backend torch --model-path RLWRLD/RLDX-1.1-FT-GR1 --device cuda \
    --runtime-profile compile --iters 50 --report results/ov_bench/gr1_bench_torch_compile.json
# benchmark_app without the Python host code, fed one recorded GR-1 fixture (needs step 2)
MAP=$(.venv/bin/python ../physical-ai-studio/tmp_scripts/dump_ov_bench_inputs.py \
    exports/rldx11_gr1_ov_a64 fixtures/gr1/000000 results/ov_bench/inputs_gr1 | tail -1)
for d in rldx11_gr1_ov_a64 rldx11_gr1_ov_a64_int8 rldx11_gr1_ov_a64_int8asym; do
  .venv/bin/benchmark_app -m exports/$d/rldx.xml -d GPU.0 -infer_precision f16 -hint latency \
      -nireq 1 -niter 100 -i "$MAP" -iop position_ids:i64 \
      -report_type no_counters -json_stats -report_folder results/ov_bench/benchmark_app/$d
done
```

The `bench` and `benchmark_app` notes from the RoboCasa section apply unchanged: feed real inputs, pass
`-iop position_ids:i64`, and ignore the reported FPS (it counts camera frames as the batch). For the
B390, run the same `bench` loop on the NUC with the exports copied over.

The recorded fixtures come from the OV f16 policy's trajectories. They are still real simulator
observations, which is all `parity` needs. To record from torch instead, start
`rldx_openvino.py serve --runtime-profile eager --record-dir fixtures/gr1` and drive it with
`rollout_policy.py` and the protocol variables above, as for RoboCasa.

Outputs: the OV runs go to `output_final/gr1_tabletop/<RUN_NAME>/` (per-task videos,
`simulation_results.csv`, `eval.log`, plus `server.log`, `manifest.json` and `summary.csv`). The torch
baseline goes to `output_final/gr1_tabletop/RLWRLD_RLDX-1.1-FT-GR1/h8_uniform_ep50_seed42_resetproto/`.

**How to read the results.**
- Pass for the fix: the export shows the cognition-row peak under the f16 limit, f16 parity has no NaN,
  and `server.log` shows no NaN or inf.
- Parity bar: the absolute 5e-2 max does not work on GR-1. The hand actions are discrete (targets of
  ±1.5 and ±3, normalized to ±1), so at an open/close transition any precision change flips a hand
  joint by the full range: normalized max |diff| about 2.0, decoded about 6. Torch bf16 does the same
  (2.01), so compare with the calibration rows instead: f16 mean and min cosine no worse than torch
  bf16, INT8 no worse than `any:fp8`. OV f32 on CPU must still be tight (no flips).
- First parity run (64 fixtures from the f16 smoke run, torch fp32 CPU reference):

  | Variant | max \|diff\| | mean \|diff\| | min cosine |
  |---|---|---|---|
  | *torch bf16, RTX 3090* | *2.01* | *1.10e-3* | *0.98096* |
  | *torch `any:fp8`, RTX 3090* | *2.02* | *2.10e-3* | *0.98079* |
  | OV f32, CPU | 8.7e-3 | 1.5e-5 | 1.00000 |
  | OV f16, B70 | 2.02 | 4.8e-4 | 0.98126 |

  OV f16 is at least as close to fp32 as upstream's bf16 path; the max comes from the same hand flips.
- INT8 asym: within upstream `any:fp8` drift on parity, as on RoboCasa.
- Closed loop: at about 60 % over 1,200 episodes the 95 % interval is about ±2.8 points, so the f16,
  INT8 and bf16 runs agree if they are inside each other's interval and near 60.3 %. Gaps of 1 to 2
  points cannot be resolved. Closed loop is not bit-reproducible (RoboCasa INT8 moved 3 points between
  identical runs).
- Report upstream's 60.3 % alongside ours, but the bf16 baseline is our own run on the same scenes.

**Status.** Done: simulator setup, the three exports (`vl_row_scale` 1/64, 2026-11-20; our cognition-row
peak went from 3.47e5 to 5.4e3), smoke runs with 64 fixtures from the f16 one, f16 parity (above) and a
torch bf16 smoke run of one task and the OV f16 full run (below), all on this machine; the INT8 asym full
run (below) on a second B70 machine; the torch bf16 full run (below) on an A100 instead of the 3090. Not
run yet: INT8 parity, latency and the `--no-f16-safe` export.

Smoke runs (episode 0 of each lane, counted from the episode videos; no NaN, inf or error in any
`server.log`):

| Run | `PnPCanToDrawerClose` | `PnPCupToDrawerClose` |
|---|---|---|
| OV f16 (`rldx11_gr1_ov_f16_smoke`) | 3/5 | 0/4 (lane 4 not recorded; no `summary.csv`) |
| OV INT8 sym (`rldx11_gr1_ov_int8_smoke`) | 3/5 | 1/5 |
| OV INT8 asym (`rldx11_gr1_ov_int8asym_smoke`) | 5/5 | 1/5 |
| torch bf16 `compile` (`RLWRLD_RLDX-1.1-FT-GR1/h8_uniform_ep5_seed42_t1_resetproto`) | not run | 1/5 |

Five episodes per task say nothing about precision.

### Result: torch bf16 `compile`, full protocol (24 tasks × 50 episodes)

```bash
N_GPUS=1 CUDA_VISIBLE_DEVICES=0 bash run_scripts/eval/gr1_tabletop/eval_gr1.sh RLWRLD/RLDX-1.1-FT-GR1
```

Upstream launcher unchanged: 8 shards in turn on one NVIDIA A100-PCIE-40GB (not the 3090 of the plan),
each with its own `run_rldx_server.py` (default runtime profile `compile`, bf16). Same protocol as the OV
runs: seed 42, 5 lanes × 10 episodes per task, 8 actions per call, 720 steps (90 calls), uniform timesteps,
reset protocol on (5 s settle, seed manifest). The noise stream is torch CUDA's, so episodes are comparable
by scene, not bit for bit. Outputs are in
`output_final/gr1_tabletop/RLWRLD_RLDX-1.1-FT-GR1/h8_uniform_ep50_seed42_resetproto/` (`manifest.json`:
commit `a11cfef`, dirty tree).

| | Value |
|---|---|
| **Success** | **58.5 % (702/1,200)** |
| 95 % binomial interval | about ±2.8 points (55.7 % to 61.3 %) |
| Upstream, same checkpoint (torch bf16 `compile`, 1,200 episodes) | 60.3 % (-1.8 points) |
| OV f16, same protocol (B70, this machine) | 57.4 % (-1.1 points vs torch) |
| OV INT8 asym, same protocol (second B70 machine) | 58.75 % (+0.25 points vs torch) |
| Policy calls | 66,713 (mean 55.6 per episode) |
| Wall time | about 12 h 26 min (2026-12-02 14:38 to 2026-12-03 03:04), shards and tasks in turn |
| Seed-manifest substitutions | 130, as expected for a full run |
| Server errors | none (no error, exception or traceback in any `eval.log` or shard log) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| torch bf16 vs upstream (60.3 %) | -1.8 points | 0.91 | 0.36 |
| OV f16 vs torch bf16 | -1.1 points | 0.54 | 0.59 |
| OV INT8 asym vs torch bf16 | +0.25 points | 0.12 | 0.90 |

Our own bf16 baseline also lands below upstream's 60.3 %, by about as much as the OV runs. So the 1.3 to
2.9-point gaps between the OV runs and upstream's number come from run-to-run variation (or the
simulator host), not from the OV export: on the same scenes, f16 and INT8 asym are within 1.1 points of
torch bf16.

By task group:

| Group | Tasks | torch bf16 | OV f16 | OV INT8 asym |
|---|---|---|---|---|
| Articulated (put in drawer/cabinet/microwave, then close) | 6 | 57.0 % (171/300) | 55.7 % | 60.0 % |
| Rearrangement (`PosttrainPnPNovel*`) | 18 | 59.0 % (531/900) | 58.0 % | 58.3 % |

Rearrangement by destination:

| Destination | Tasks | torch bf16 | OV f16 | OV INT8 asym |
|---|---|---|---|---|
| Basket | 2 | 68.0 % (68/100) | 57.0 % | 65.0 % |
| Pot | 2 | 66.0 % (66/100) | 59.0 % | 61.0 % |
| Plate | 3 | 65.3 % (98/150) | 74.0 % | 78.0 % |
| Cardboard box | 3 | 60.7 % (91/150) | 58.0 % | 58.7 % |
| Bowl | 2 | 59.0 % (59/100) | 50.0 % | 54.0 % |
| Pan | 2 | 58.0 % (58/100) | 65.0 % | 60.0 % |
| Tiered basket | 2 | 51.0 % (51/100) | 55.0 % | 44.0 % |
| Tiered shelf | 2 | 40.0 % (40/100) | 38.0 % | 36.0 % |

Per task, sorted by torch success. Mean policy calls over all episodes and over successful ones; the
limit is 90 calls:

| Task | torch bf16 | Rate | Mean calls (all / success) | OV f16 | OV INT8 asym |
|---|---|---|---|---|---|
| PnPBottleToCabinetClose | 41/50 | 82 % | 52.0 / 43.6 | 34/50 | 41/50 |
| PosttrainPnPNovelFromPlateToPlateSplitA | 41/50 | 82 % | 38.1 / 26.7 | 41/50 | 42/50 |
| PnPCanToDrawerClose | 38/50 | 76 % | 49.8 / 37.1 | 36/50 | 39/50 |
| PnPWineToCabinetClose | 37/50 | 74 % | 67.6 / 59.8 | 38/50 | 39/50 |
| PosttrainPnPNovelFromTrayToCardboardboxSplitA | 37/50 | 74 % | 42.0 / 25.1 | 29/50 | 32/50 |
| PosttrainPnPNovelFromTrayToPotSplitA | 35/50 | 70 % | 45.7 / 26.7 | 30/50 | 31/50 |
| PosttrainPnPNovelFromCuttingboardToBasketSplitA | 34/50 | 68 % | 48.4 / 28.9 | 31/50 | 32/50 |
| PosttrainPnPNovelFromPlacematToBasketSplitA | 34/50 | 68 % | 48.6 / 29.1 | 26/50 | 33/50 |
| PosttrainPnPNovelFromPlacematToBowlSplitA | 33/50 | 66 % | 46.5 / 24.1 | 28/50 | 29/50 |
| PosttrainPnPNovelFromCuttingboardToPotSplitA | 31/50 | 62 % | 52.0 / 28.7 | 29/50 | 30/50 |
| PosttrainPnPNovelFromTrayToPlateSplitA | 31/50 | 62 % | 49.9 / 25.3 | 36/50 | 40/50 |
| PosttrainPnPNovelFromCuttingboardToPanSplitA | 30/50 | 60 % | 52.5 / 27.4 | 33/50 | 30/50 |
| PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA | 29/50 | 58 % | 52.4 / 25.1 | 28/50 | 29/50 |
| PosttrainPnPNovelFromPlateToPanSplitA | 28/50 | 56 % | 56.8 / 30.7 | 32/50 | 30/50 |
| PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA | 26/50 | 52 % | 58.7 / 29.9 | 27/50 | 23/50 |
| PosttrainPnPNovelFromPlacematToPlateSplitA | 26/50 | 52 % | 55.7 / 24.1 | 34/50 | 35/50 |
| PosttrainPnPNovelFromPlateToBowlSplitA | 26/50 | 52 % | 56.1 / 24.8 | 22/50 | 25/50 |
| PosttrainPnPNovelFromPlateToCardboardboxSplitA | 25/50 | 50 % | 57.3 / 24.6 | 30/50 | 27/50 |
| PosttrainPnPNovelFromTrayToTieredbasketSplitA | 25/50 | 50 % | 59.0 / 28.0 | 28/50 | 21/50 |
| PosttrainPnPNovelFromTrayToTieredshelfSplitA | 23/50 | 46 % | 61.7 / 28.5 | 21/50 | 19/50 |
| PnPCupToDrawerClose | 21/50 | 42 % | 64.8 / 29.9 | 22/50 | 19/50 |
| PnPMilkToMicrowaveClose | 21/50 | 42 % | 69.1 / 40.2 | 22/50 | 24/50 |
| PosttrainPnPNovelFromPlacematToTieredshelfSplitA | 17/50 | 34 % | 69.4 / 29.4 | 17/50 | 17/50 |
| PnPPotatoToMicrowaveClose | 13/50 | 26 % | 80.3 / 52.7 | 15/50 | 18/50 |

Observations:
- All 498 failures ran to the step limit (90 calls), as in both OV runs. No episode ended early.
- The weak tasks are the same in all three runs: potato to microwave (torch 26 %, f16 30 %, INT8 36 %),
  `PlacematToTieredshelf` (34 % in all three), milk to microwave and `PnPCupToDrawerClose` (42 to 48 %).
  They come from the checkpoint, not from the OV export or INT8.
- Per task, torch is above f16 on 11 tasks, equal on 2 and below on 11; against INT8 asym, above on 11,
  equal on 4 and below on 9. The largest per-task gaps go both ways (torch vs f16: `TrayToCardboardbox` and
  `PlacematToBasket` +8, `PlacematToPlate` -8; torch vs INT8: `TrayToCardboardbox` +5, `PlacematToPlate` and
  `TrayToPlate` -9), within the per-task noise (n=50, about ±14 points).
- Plate destinations are the easiest for both OV runs (74 %, 78 %) but only third for torch (65.3 %),
  because of `PlacematToPlate` and `TrayToPlate`. Across all 8 destinations no precision is consistently
  ahead.
- Per lane (scene layout seed): 142, 127, 157, 130 and 146 of 240 (52.9 % to 65.4 %). Lane 1 is again the
  hardest (52.9 %; f16 52.1 %, INT8 52.9 %), so the lane difficulty comes from the scenes.
- Episode 0 of every lane uses the smoke-run scenes: 4/5 on `PnPCanToDrawerClose` and 1/5 on
  `PnPCupToDrawerClose` (torch smoke run: 1/5 on `PnPCupToDrawerClose`).

### Result: OV f16, full protocol (24 tasks × 50 episodes)

```bash
N_EPISODES=50 bash $R rldx11_gr1_ov_f16 exports/rldx11_gr1_ov_a64 GPU.0
```

Export `exports/rldx11_gr1_ov_a64` (FP16 weights, `vl_row_scale` 1/64) on the B70 (`GPU.0`) of this
machine, f16 inference precision (device default), seed 42, 5 lanes × 10 episodes per task, 8 actions per
call, 720 steps (90 calls), uniform timesteps, reset protocol on (5 s settle, seed manifest),
`MAX_PARALLEL=4`. Outputs are in `output_final/gr1_tabletop/rldx11_gr1_ov_f16/`.

| | Value |
|---|---|
| **Success** | **57.4 % (689/1,200)** |
| 95 % binomial interval | about ±2.8 points (54.6 % to 60.2 %) |
| Upstream, same checkpoint (torch bf16 `compile`, 1,200 episodes) | 60.3 % (-2.9 points) |
| Policy calls | 67,937 (mean 56.6 per episode) |
| Wall time | about 3 h 42 min (2026-11-25, 18:34 to 22:16) |
| Seed-manifest substitutions | 130, as expected for a full run |
| Server errors | none (no error, traceback, NaN or inf in `server.log` or any `eval.log`) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| OV f16 vs upstream bf16 (60.3 %) | -2.9 points | 1.43 | 0.15 |

OV f16 is in range, but at the low edge. Upstream's 60.3 % sits 0.1 point above the interval, so the
strict "inside each other's interval" reading is borderline. That reading treats upstream's number as
exact; it is itself a 1,200-episode sample, and the two-proportion test above finds no significant gap.
Closed loop also moves by a few points between identical runs (RoboCasa INT8 asym: 3 points). f16
open-loop parity is closer to fp32 than torch bf16 (mean 4.8e-4 vs 1.10e-3), so f16 precision is not the
likely cause. The torch bf16 run on the same scenes settles it: 58.5 %, 1.1 points above f16
([above](#result-torch-bf16-compile-full-protocol-24-tasks--50-episodes)). The checkpoint with the largest
f16 overflow (385k) runs 1,200 episodes in f16 with no NaN, so the VL-row rescale holds in closed loop.

By task group:

| Group | Tasks | OV f16 |
|---|---|---|
| Articulated (put in drawer/cabinet/microwave, then close) | 6 | 55.7 % (167/300) |
| Rearrangement (`PosttrainPnPNovel*`) | 18 | 58.0 % (522/900) |

Rearrangement by destination:

| Destination | Tasks | OV f16 |
|---|---|---|
| Plate | 3 | 74.0 % (111/150) |
| Pan | 2 | 65.0 % (65/100) |
| Pot | 2 | 59.0 % (59/100) |
| Cardboard box | 3 | 58.0 % (87/150) |
| Basket | 2 | 57.0 % (57/100) |
| Tiered basket | 2 | 55.0 % (55/100) |
| Bowl | 2 | 50.0 % (50/100) |
| Tiered shelf | 2 | 38.0 % (38/100) |

Per task, sorted by OV f16 success. Mean policy calls over all episodes and over successful ones; the
limit is 90 calls:

| Task | OV f16 | Rate | Mean calls (all / success) |
|---|---|---|---|
| PosttrainPnPNovelFromPlateToPlateSplitA | 41/50 | 82 % | 36.3 / 24.5 |
| PnPWineToCabinetClose | 38/50 | 76 % | 68.2 / 61.3 |
| PnPCanToDrawerClose | 36/50 | 72 % | 52.3 / 37.6 |
| PosttrainPnPNovelFromTrayToPlateSplitA | 36/50 | 72 % | 46.0 / 28.9 |
| PnPBottleToCabinetClose | 34/50 | 68 % | 58.1 / 43.1 |
| PosttrainPnPNovelFromPlacematToPlateSplitA | 34/50 | 68 % | 45.4 / 24.4 |
| PosttrainPnPNovelFromCuttingboardToPanSplitA | 33/50 | 66 % | 49.1 / 28.0 |
| PosttrainPnPNovelFromPlateToPanSplitA | 32/50 | 64 % | 50.3 / 28.0 |
| PosttrainPnPNovelFromCuttingboardToBasketSplitA | 31/50 | 62 % | 51.9 / 28.6 |
| PosttrainPnPNovelFromPlateToCardboardboxSplitA | 30/50 | 60 % | 51.0 / 25.0 |
| PosttrainPnPNovelFromTrayToPotSplitA | 30/50 | 60 % | 52.1 / 26.9 |
| PosttrainPnPNovelFromCuttingboardToPotSplitA | 29/50 | 58 % | 51.5 / 23.7 |
| PosttrainPnPNovelFromTrayToCardboardboxSplitA | 29/50 | 58 % | 52.3 / 24.9 |
| PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA | 28/50 | 56 % | 54.9 / 27.2 |
| PosttrainPnPNovelFromPlacematToBowlSplitA | 28/50 | 56 % | 54.9 / 27.3 |
| PosttrainPnPNovelFromTrayToTieredbasketSplitA | 28/50 | 56 % | 56.3 / 29.9 |
| PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA | 27/50 | 54 % | 58.9 / 32.4 |
| PosttrainPnPNovelFromPlacematToBasketSplitA | 26/50 | 52 % | 60.3 / 32.9 |
| PnPCupToDrawerClose | 22/50 | 44 % | 62.4 / 27.3 |
| PnPMilkToMicrowaveClose | 22/50 | 44 % | 68.6 / 41.4 |
| PosttrainPnPNovelFromPlateToBowlSplitA | 22/50 | 44 % | 62.9 / 28.4 |
| PosttrainPnPNovelFromTrayToTieredshelfSplitA | 21/50 | 42 % | 65.1 / 30.7 |
| PosttrainPnPNovelFromPlacematToTieredshelfSplitA | 17/50 | 34 % | 70.2 / 31.8 |
| PnPPotatoToMicrowaveClose | 15/50 | 30 % | 79.6 / 55.3 |

Observations:
- All 511 failures ran to the step limit (90 calls). No episode ended early, and nothing crashed or
  errored on the server.
- The weak spots are tiered shelf destinations (38 %), the microwave tasks (milk 44 %, potato 30 %) and
  `PnPCupToDrawerClose` (44 %). Plate destinations are the easiest (74 %).
- Per lane (scene layout seed), success ranges from 125/240 (52.1 %, lane 1) to 146/240 (60.8 %, lanes 2
  and 4).
- Episode 0 of every lane uses the smoke-run scenes: 3/5 on `PnPCanToDrawerClose` and 1/5 on
  `PnPCupToDrawerClose`, against 3/5 and 0/4 in the f16 smoke run. Same export and seeds, again not
  bit-reproducible.
- This run alone cannot say whether the weak tasks come from the checkpoint. That needs the torch bf16
  run (above) and the INT8 asym run (below) on the same protocol.

### Result: INT8 asym, full protocol (24 tasks × 50 episodes)

> Run on a second machine with a B70. Its outputs are on that machine, not in this checkout.

```bash
N_EPISODES=50 bash $R rldx11_gr1_ov_int8asym exports/rldx11_gr1_ov_a64_int8asym GPU.0
```

Export `exports/rldx11_gr1_ov_a64_int8asym` (`int8_asym`, `vl_row_scale` 1/64) on the B70 (`GPU.0`) of a
second machine, f16 inference precision (device default). Same protocol as the OV f16 run: seed 42, 5 lanes
× 10 episodes per task, 8 actions per call, 720 steps (90 calls), uniform timesteps, reset protocol on (same
seed-manifest hash), `MAX_PARALLEL=4`. Outputs are in `output_final/gr1_tabletop/rldx11_gr1_ov_int8asym/`.

| | Value |
|---|---|
| **Success** | **58.75 % (705/1,200)** |
| 95 % binomial interval | about ±2.8 points (56.0 % to 61.5 %) |
| Upstream, same checkpoint (torch bf16 `compile`, 1,200 episodes) | 60.3 % (-1.55 points) |
| OV f16, same protocol (B70, this machine) | 57.4 % (+1.35 points) |
| Policy calls | 66,931 (mean 55.8 per episode) |
| Wall time | about 3 h 47 min (17:16 to 21:03) |
| Seed-manifest substitutions | 130, as expected for a full run |
| Server errors | none (no error or traceback in `server.log` or any `eval.log`) |

| Comparison | Gap | z | p (two-sided) |
|---|---|---|---|
| OV INT8 asym vs upstream bf16 (60.3 %) | -1.55 points | 0.77 | 0.44 |
| OV INT8 asym vs OV f16 (57.4 %) | +1.35 points | 0.66 | 0.51 |

INT8 asym is 1.55 points below upstream's 60.3 % and 1.35 points above OV f16; neither gap is
significant. INT8 runs the same f16 graph plus weight quantization, so scoring above f16 means weight
quantization costs no measurable accuracy here. As with f16, the run had no NaN-driven failures: every
episode either succeeded or ran to the step limit.

By task group:

| Group | Tasks | OV INT8 asym | OV f16 |
|---|---|---|---|
| Articulated (put in drawer/cabinet/microwave, then close) | 6 | 60.0 % (180/300) | 55.7 % |
| Rearrangement (`PosttrainPnPNovel*`) | 18 | 58.3 % (525/900) | 58.0 % |

Rearrangement by destination:

| Destination | Tasks | OV INT8 asym | OV f16 |
|---|---|---|---|
| Plate | 3 | 78.0 % (117/150) | 74.0 % |
| Basket | 2 | 65.0 % (65/100) | 57.0 % |
| Pot | 2 | 61.0 % (61/100) | 59.0 % |
| Pan | 2 | 60.0 % (60/100) | 65.0 % |
| Cardboard box | 3 | 58.7 % (88/150) | 58.0 % |
| Bowl | 2 | 54.0 % (54/100) | 50.0 % |
| Tiered basket | 2 | 44.0 % (44/100) | 55.0 % |
| Tiered shelf | 2 | 36.0 % (36/100) | 38.0 % |

Per task, sorted by OV INT8 asym success. Mean policy calls over all episodes and over successful ones; the
limit is 90 calls:

| Task | OV INT8 asym | Rate | Mean calls (all / success) | OV f16 |
|---|---|---|---|---|
| PosttrainPnPNovelFromPlateToPlateSplitA | 42/50 | 84 % | 36.4 / 26.2 | 41/50 |
| PnPBottleToCabinetClose | 41/50 | 82 % | 52.3 / 44.0 | 34/50 |
| PosttrainPnPNovelFromTrayToPlateSplitA | 40/50 | 80 % | 39.9 / 27.4 | 36/50 |
| PnPCanToDrawerClose | 39/50 | 78 % | 49.1 / 37.6 | 36/50 |
| PnPWineToCabinetClose | 39/50 | 78 % | 66.3 / 59.7 | 38/50 |
| PosttrainPnPNovelFromPlacematToPlateSplitA | 35/50 | 70 % | 44.0 / 24.3 | 34/50 |
| PosttrainPnPNovelFromPlacematToBasketSplitA | 33/50 | 66 % | 52.5 / 33.2 | 26/50 |
| PosttrainPnPNovelFromCuttingboardToBasketSplitA | 32/50 | 64 % | 51.9 / 30.5 | 31/50 |
| PosttrainPnPNovelFromTrayToCardboardboxSplitA | 32/50 | 64 % | 48.1 / 24.6 | 29/50 |
| PosttrainPnPNovelFromTrayToPotSplitA | 31/50 | 62 % | 50.0 / 25.5 | 30/50 |
| PosttrainPnPNovelFromCuttingboardToPanSplitA | 30/50 | 60 % | 51.5 / 25.8 | 33/50 |
| PosttrainPnPNovelFromCuttingboardToPotSplitA | 30/50 | 60 % | 51.6 / 26.0 | 29/50 |
| PosttrainPnPNovelFromPlateToPanSplitA | 30/50 | 60 % | 51.0 / 24.9 | 32/50 |
| PosttrainPnPNovelFromCuttingboardToCardboardboxSplitA | 29/50 | 58 % | 56.1 / 31.6 | 28/50 |
| PosttrainPnPNovelFromPlacematToBowlSplitA | 29/50 | 58 % | 51.9 / 24.4 | 28/50 |
| PosttrainPnPNovelFromPlateToCardboardboxSplitA | 27/50 | 54 % | 53.9 / 23.2 | 30/50 |
| PosttrainPnPNovelFromPlateToBowlSplitA | 25/50 | 50 % | 58.6 / 27.2 | 22/50 |
| PnPMilkToMicrowaveClose | 24/50 | 48 % | 66.8 / 41.7 | 22/50 |
| PosttrainPnPNovelFromCuttingboardToTieredbasketSplitA | 23/50 | 46 % | 62.1 / 29.3 | 27/50 |
| PosttrainPnPNovelFromTrayToTieredbasketSplitA | 21/50 | 42 % | 65.4 / 31.5 | 28/50 |
| PnPCupToDrawerClose | 19/50 | 38 % | 65.9 / 26.5 | 22/50 |
| PosttrainPnPNovelFromTrayToTieredshelfSplitA | 19/50 | 38 % | 67.0 / 29.5 | 21/50 |
| PnPPotatoToMicrowaveClose | 18/50 | 36 % | 77.0 / 53.8 | 15/50 |
| PosttrainPnPNovelFromPlacematToTieredshelfSplitA | 17/50 | 34 % | 69.0 / 28.3 | 17/50 |

Observations:
- All 495 failures ran to the step limit (90 calls). No episode ended early, and nothing crashed or
  errored on the server.
- The weak spots are the same as for OV f16: tiered destinations (shelf 36 %, basket 44 %), the microwave
  tasks (milk 48 %, potato 36 %) and `PnPCupToDrawerClose` (38 %). Plate destinations are again the
  easiest (78 %). So these weak spots come from the checkpoint, not from INT8.
- Per task, INT8 asym is above f16 on 16 tasks, equal on 1 and below on 7, mostly by 1 to 3 episodes. The
  largest gaps go both ways: `PnPBottleToCabinetClose` and `PlacematToBasket` +7, `TrayToTieredbasket` -7
  (n=50 per task, ±about 14 points). The two runs were on different machines, so a small systematic
  difference from the simulator host cannot be ruled out; the pooled gap is not significant.
- Per lane (scene layout seed), success ranges from 127/240 (52.9 %, lane 1) to 151/240 (62.9 %,
  lane 2). Lane 1 is also the hardest for OV f16 (52.1 %).
- Episode 0 of every lane uses the smoke-run scenes. The smoke runs are in the table above (f16 3/5 and
  0/4, INT8 asym 5/5 and 1/5). Five episodes say nothing about precision.

## Artifacts

| Path | What |
|---|---|
| `RLDX-1/run_scripts/export/rldx_openvino.py` | `export` (`--hidden-alignment`, `--vl-row-scale`, `--no-f16-safe`, `--no-split-vision-qkv`), `quantize` (NNCF), `parity`, `bench`, `serve`, `--ov-config KEY=VALUE` |
| `RLDX-1/rldx/model/export.py` | `RLDXExport`: the traced `get_action` wrapper, layout check, first-step untie |
| `RLDX-1/run_scripts/export/eval_libero_openvino.sh` | Closed-loop LIBERO with the OV server; `N_ENVS`, `[progress]` lines |
| `RLDX-1/run_scripts/export/eval_robocasa_openvino.sh` | Closed-loop RoboCasa with the OV server; full or partial (`N_EPISODES`, `TASKS`, `TASK_LIMIT`) |
| `RLDX-1/run_scripts/export/eval_gr1_openvino.sh` | Closed-loop GR-1 Tabletop with the OV server and the reset protocol; `RECORD_DIR` for fixtures |
| `RLDX-1/results/ov_bench/*.json` | Bench and parity reports |
| `RLDX-1/exports/rldx11_{robocasa,gr1}_ov_a64{,_int8,_int8asym}` | RoboCasa and GR-1 IRs, VL-row rescale 1/64 (2026-11-20) |
| `RLDX-1/exports/rldx11_robocasa_ov_a{64,128}_opt{,_int8asym}`, `rldx11_robocasa_ov_a128_opt_int8sym` | RoboCasa IRs with the export optimizations (2026-12-01; INT8 sym 2026-12-03) |
| `RLDX-1/results/ov_opt/` | Export, quantize, bench, parity and profile logs for the export optimizations |
| `physical-ai-studio/tmp_scripts/rldx11_ov_profile_ops.py`, `rldx11_ov_sdpa_probe.py` | GPU time per op type; which SDPA shapes the GPU plugin fuses |
| `RLDX-1/fixtures/{libero,robocasa,gr1}`, `RLDX-1/fixtures/rldx11_*_ref_fp32.npz` | Parity fixtures (8, 33, 64) and cached fp32 references |
| `/tmp/rldx11_libero_img_ov_a64`, `/tmp/rldx11_libero_img_ov_a64_int8` | LIBERO f16 and INT8 IRs, 1/16 rescale. Deleted; re-export to reproduce |
| `/tmp/ov_prof_types.py` (B390 NUC) | GPU time per op type, per (type, kernel) and top nodes for an export and fixture (`PERF_COUNT`) |
| `RLDX-1/rldx11_ov_meeting_2026-12-03.md` | Notes for the 2026-12-03 sync with Chon-Ming (B390 comparison, questions, action items) |
| Second B70 machine: `output_final/robocasa/rldx11_ov_int8asym/`, `output_final/gr1_tabletop/rldx11_gr1_ov_int8asym/` | Full-protocol INT8 asym runs (not copied here) |
| `RLDX-1/output_final/gr1_tabletop/rldx11_gr1_ov_f16/` | Full-protocol GR-1 OV f16 run |
| `RLDX-1/output_final/robocasa/rldx11_ov_a128_opt_int8sym/` | Full-protocol RoboCasa INT8 sym run, optimized IR + OV plugin patches |
| `RLDX-1/output_final/robocasa/rldx11_ov_int8sym_opt/` | Full-protocol RoboCasa INT8 sym run, layout-fix IR on the `c9a0929` build (2026-12-11) |
| Host `fst-System-Product-Name`: `~/RLDX-1/output_final/robocasa/rldx11_ov_f16/` | Full-protocol RoboCasa f16 run, layout-fix IR on the `c9a0929` build (2026-12-18) |
| `RLDX-1/output_final/robocasa/RLWRLD/RLDX-1.1-FT-ROBOCASA/` | Full-protocol RoboCasa torch bf16 `compile` run (A100, upstream `eval_robocasa.sh`, 2026-12-21); `swap_cycles.json` lists the swap-chain re-runs |
| `RLDX-1/output_final/gr1_tabletop/RLWRLD_RLDX-1.1-FT-GR1/h8_uniform_ep50_seed42_resetproto/` | Full-protocol GR-1 torch bf16 `compile` run (A100, upstream `eval_gr1.sh`) |

## TODO

Accuracy:
- [x] OV f16 closed-loop baseline (`_a64`), `N_EPISODES=10`: 97.5 % vs INT8 97.25 %.
- [ ] Torch `compile` closed-loop baseline of `-IMG` on the RTX 3090, same settings.
- [ ] Repeat f16 and INT8 with `N_EPISODES=50` to match upstream reporting and tighten the interval.
- [ ] Calibrate the parity bar: measure torch bf16 vs fp32 drift on the same fixtures and set `atol`
      from it instead of the fixed 5e-2.
- [ ] If INT8 costs accuracy on LIBERO: keep sensitive layers in f16 (`quantize --ignore`, e.g. MSAT
      `sa_*`) or use `int8_asym` (already the choice for RoboCasa and GR-1).

Latency:
- [ ] Profile the padded INT8 IR to see where the remaining 37 ms goes (action model vs text vs vision).
- [ ] Try INT4 (`int4_sym --group-size 128 --ratio ...`) on the text MLPs, which are bandwidth-bound.
- [x] Check smaller costs: `masked_scatter/NonZero`, Transpose/permute. Removed by the RoboCasa export
      optimizations (2026-12-01), along with fused SDPA for vision and text.
- [x] Closed-loop RoboCasa on `rldx11_robocasa_ov_a128_opt_int8sym` with the plugin patches, full
      protocol: 72.75 % (873/1,200).
- [ ] Closed-loop RoboCasa on `rldx11_robocasa_ov_a128_opt_int8asym` before switching evals (f16 done:
      71.6 %, layout-fix IR on the `c9a0929` build).
- [ ] Re-export GR-1 and LIBERO with the export optimizations; bench and parity.
- [x] Try Chon-Ming's plugin patches on the B70 (source build `2abe4c9`): INT8 asym 78.3 → 75.1 ms
      (-4.1 %), INT8 sym 71.8 ms.
- [x] Build Chon-Ming's 2026-12-09 series (OpenVINO `c9a0929` + 9 patches) and bench the INT8 IRs on the
      B390: sym 224.6 → 214.1 ms, asym 232.6 → 219.9 ms.
- [x] Find the gap to Chon-Ming's IR on the same NUC: 81 vision-attention Transposes; fixed, B390 INT8 sym
      214.1 → 200.1 ms (his IR: 212.5 ms per step).
- [x] Commit the vision-attention layout fix (`88578f2`).
- [x] Re-export with the fix and bench INT8 on the B70 (`c9a0929` build): sym 67.1 ms, asym 69.6 ms.
- [ ] INT8 sym parity on `_tfix_int8sym`; re-export f16 and INT8 asym on the B390 and re-bench; bench the
      re-exported f16 IR on the B70.
- [ ] Optional: pad only the action-model `w3` on the B390 (vision `fc2` K-pad costs about 0.9 ms net there).
- [x] Full-protocol RoboCasa, INT8 sym layout-fix IR on the `c9a0929` build (B70): 73.25 % (879/1,200),
      as `rldx11_ov_int8sym_opt`.
- [ ] On the `c9a0929` build: bench f16 on the B390 and the B70, INT8 sym parity.
- [x] Bench the optimized INT8 asym IR on the B390: 283.0 → 251.7 ms (-11 %).
- [x] Optimized f16 IR on the B390 with the plugin patches: 368.7 → 346.1 ms (-6.1 %).
- [x] Bench the optimized f16 and INT8 sym IRs on the B390: f16 395.1 → 368.7 ms (-6.7 %), sym
      279.0 → 247.9 ms (-11.1 %).
- [ ] Test OV `ACTIVATIONS_SCALE_FACTOR` as a replacement for the manual residual rescale (needs a
      `--no-f16-safe` export).

RoboCasa (the benchmark RLDX's `docs/optimization.md` table uses: `RLDX-1.1-FT-ROBOCASA`, 3 cameras × 4
frames, 24 kitchen tasks × 50 episodes, success 73.1 % `compile` / 71.4 % `any:fp8` on Thor):
- [x] Free disk (265 GB free now).
- [x] Set up the simulator: `run_scripts/eval/robocasa_kitchen/setup_robocasa.sh` (robosuite 1.5.1;
      assets already on disk; `INSTALL_FLASH_ATTN=0`).
- [x] Record RoboCasa fixtures with the torch server (33 observations, 6 tasks).
- [x] Export `RLDX-1.1-FT-ROBOCASA` at batch 1 with `--hidden-alignment 64`, f16 and INT8 (sym, asym).
      `motion_block` needed the `aten::diagonal` rewrite; the residual rescale still covers the action model.
- [x] Open-loop precision: f32/f16 pass the bf16-calibrated bar; INT8 asym is within upstream `any:fp8` drift.
- [ ] Optional: get INT8 under the 5e-2 absolute bar (asym with text `down_proj` kept f16, or a
      data-aware NNCF pass) if closed loop shows a gap to f16.
- [ ] Latency, same checkpoint and input as the upstream table: `bench` on the RTX 3090 (`eager`,
      `compile`, `any:bf16`, `--limits-batch 3`) and on the B70 (OV f16, INT8).
- [x] OV closed-loop runner `run_scripts/export/eval_robocasa_openvino.sh` (upstream `eval_robocasa.sh`
      untouched): same protocol, each lane at batch 1. Quick check passed (2 tasks × 5 episodes).
- [x] OV INT8 asym on the B70, `N_EPISODES=10`: 72.9 % (175/240).
- [x] OV f16 on the B70, same protocol, to compare with INT8 asym: superseded by the full-protocol run below.
- [x] Torch baseline with upstream `eval_robocasa.sh` (`N_GPUS=1`): 70.83 % (850/1,200), on an A100.
- [x] Full protocol (`N_EPISODES=50`) for INT8 asym: 71.8 % (861/1,200), second machine.
- [x] Full protocol for INT8 sym on the optimized IR with the plugin patches: 72.75 % (873/1,200).
- [x] Full protocol (`N_EPISODES=50`) for f16, to compare with INT8 per task (stove, microwave PnP):
      71.6 % (859/1,200), same weak tasks as INT8 (layout-fix IR, `c9a0929` build, another B70 host).
- [x] Re-export with the VL-row rescale (2026-11-20) and re-run `bench` (106.8 / 86.5 / 89.1 ms).
- [ ] Re-check parity on the unoptimized VL-row IRs (`_a64*`). Done for the optimized f16 and INT8 asym IRs.
- [ ] INT8 sym parity on `rldx11_robocasa_ov_a128_opt_int8sym`.
- [ ] Record `vl_row_scale` in the RoboCasa runner's `manifest.json`, as the GR-1 runner does.

GR-1 Tabletop (`RLDX-1.1-FT-GR1`, requested by upstream; 24 tasks × 50 episodes, reported 60.3 %):
- [x] OV closed-loop runner `run_scripts/export/eval_gr1_openvino.sh` (upstream `eval_gr1.sh` untouched).
- [x] Set up the simulator (`INSTALL_FLASH_ATTN=0 setup_gr1.sh`) and download the checkpoint.
- [x] Export f16 (VL-row rescale), INT8 sym and INT8 asym; cognition-row peak 3.47e5 -> 5.4e3.
- [ ] Optional: `--no-f16-safe` export to show the overflow on GPU f16.
- [x] Smoke runs (f16 with `RECORD_DIR`, INT8 sym, INT8 asym). The f16 one is missing lane 4 of
      `PnPCupToDrawerClose`.
- [x] Open-loop parity: f32, f16, torch bf16 / `any:fp8`.
- [ ] Open-loop parity: INT8 sym and asym.
- [x] Full protocol, OV INT8 asym on the B70: 58.75 % (705/1,200), second machine.
- [x] Full protocol, OV f16 on the B70: 57.4 % (689/1,200), this machine.
- [x] Full protocol: torch bf16 `compile` (`eval_gr1.sh`, `N_GPUS=1`): 58.5 % (702/1,200), on an A100.
- [ ] Latency: `bench` for f16, INT8 sym and INT8 asym on the B70 (and B390), torch `compile` on the 3090,
      `benchmark_app` on the B70.
- [ ] Same three runs on RoboCasa with the new rescale (IRs re-exported), and report both benchmarks to upstream.

Engineering:
- [ ] Batch > 1 export, so `N_ENVS=5` works and throughput can be measured.
- [ ] Port `--hidden-alignment` and the INT8 path into the Studio library export
      (`physicalai-train`) and the Runtime manifest.
- [x] Keep exports in `exports/`: RoboCasa and GR-1 are there. The LIBERO IRs in `/tmp` were lost; re-export
      them into `exports/`.
- [x] Commit `run_scripts/export/` and the model changes (on `dev-1.1-chon-ming`).
- [ ] Drop the `.mT` rewrite once the minimum OpenVINO release includes #38789; drop the `torch.diagonal`
      rewrite after #39529 merges and ships (check both against stock OpenVINO before removing).
- [x] Drop the zero-length slice guards in `msat.py` (#38353, OpenVINO 2026.5.0); done 2026-12-20 together with
      requiring OpenVINO 2027.0.0 in the scripts.
- [ ] Check whether #38353 also covers `_is_input` (empty tensors as graph inputs) before dropping that too.
- [ ] Bump OpenVINO's oneDNN past #6754 (or wait for the release that does) and re-bench the B390.
