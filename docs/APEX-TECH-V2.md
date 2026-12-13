# Apex Tech V2

**Technology generation:** Apex Tech V2
**BioCompute release:** v0.9.4
**Primary physical target:** Radeon RX 5700 XT (Navi 10 / RDNA 1).
RX 9070 XT development is frozen; existing compatibility code is retained.

Apex Tech V2 is a native FP32 Vulkan training implementation for the Sinclair-style decoder architecture. It does not require PyTorch for execution. PyTorch remains an independent correctness reference.

## Implemented

- Scalar and aligned vector direct-transpose GEMM, including rectangular forward and backward operations with dimensions beyond 1024. Safe scalar fallback for unaligned shapes.
- Configurable batch, sequence, embedding width, head count, layer count and vocabulary. Limits: batch 8, context 128, width 640, heads 32, layers 10, vocabulary 8000, and at most 1024 tokens per batch. Width must be divisible by heads.
- Multihead causal attention with separate batch sequences, softmax and backward operations, fourfold MLP, erf-approximation GELU, affine layer normalization and tied token/output embeddings.
- Deterministic inverted dropout, including attention probabilities, residual branches and embedding input. The native RNG is not PyTorch's RNG.
- GPU forward/backward, global gradient-norm clipping at 1.0, AdamW with betas (0.9, 0.95), epsilon 1e-8 and weight decay 0.01.
- Device-resident weights, moments, gradients and activations. Layer-by-layer command submissions and shared backward scratch; batched optimizer dispatches. Only loss/gradient-clip diagnostics and checkpointing require model readback; batch token IDs are uploaded.
- Native token corpus mode, independent validation corpus, held-out loss sampling and versioned native checkpoints preserving parameters, optimizer moments and step. Resume checks the architecture, dropout, learning rate and corpus identity (noncryptographic fingerprint).
- Small independent PyTorch reference test for logits, every trainable gradient and clipped AdamW updates with dropout disabled. Separate dropout and resume tests.

## Build

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

From the repository root (Windows):

```powershell
.\build\Release\biocompute_apex_v2.exe 2 4 8 2 2 16 3 build 0 0 .001
.\build\Release\biocompute_apex_v2.exe 2 3 6 3 2 13 3 build 0 .1 .001
```

Arguments: batch, context, width, heads, layers, vocabulary, total steps, shader directory, device index, dropout, learning rate. The basic invocation uses a synthetic token batch.

Sinclair architecture smoke, start with batch 1 and one step on the 5700 XT only after small tests pass:

```powershell
.\build\Release\biocompute_apex_v2.exe 1 128 640 10 10 8000 1 build 0 .1 .0003
```

This shape is supported by the runtime limits but has not been validated on physical hardware. Record memory allocation, duration and loss. Do not treat a synthetic step as a training benchmark.

## Corpus and checkpoints

Use separate little-endian uint32 token files containing IDs from the exact same tokenizer, with every ID below the selected vocabulary size. Each corpus must contain more than context tokens. Select the train/validation split before export; distinct paths do not prove absence of data overlap. Validation uses four fixed-seed sampled batches with dropout disabled. Native mode uses fixed LR, not Sinclair's warmup/cosine schedule.

```powershell
.\build\Release\biocompute_apex_v2.exe 1 128 640 10 10 8000 5 build 0 .1 .0003 --corpus train.u32 val.u32 native-step5.bin
.\build\Release\biocompute_apex_v2.exe 1 128 640 10 10 8000 10 build 0 .1 .0003 --corpus train.u32 val.u32 native-step10.bin native-step5.bin
```

These are proposed hardware validation commands, not measured results. Checkpoints use a V2-specific binary format and are not interchangeable with existing PyTorch .pt checkpoints. The optional raw FP32 weights/evidence path is for parity testing and expects the exact native parameter order. It does not constitute general PyTorch checkpoint conversion.

## Limits and release gates

Apex Tech V2 is not yet a validated replacement for all Sinclair training. The full 54,419,200-parameter configuration is not proven on a physical RX 5700 XT, and sustained speed, thermal behavior and time to equal validation loss remain unknown. Do not infer performance from the older batched square GEMM results.

The earlier V1 arena remains in use, now with scratch reuse across layers. A general free-list tensor allocator, independent transfer queue, asynchronous graph scheduler, automatic runtime tuning-cache consumption, mixed-precision training, gradient accumulation, activation checkpointing, a warmup/cosine learning-rate schedule and native text generation are not completed in V2. The default legacy bridge is unchanged. Existing RDNA 4 features are frozen rather than removed.

Validate small tests, then progressively scale the architecture and verify finite loss, parameter count, memory allocation, gradients and optimizer state. Compare against PyTorch with identical model initialization, tokenizer, batches, precision, objective and optimizer. Only after training on the real corpus and matching held-out learning curves should native execution replace the established training route.
