# MetalCompute

A minimal, end-to-end **Metal compute** example for Apple Silicon GPUs.

This project demonstrates how to write a GPU kernel in the Metal Shading
Language (MSL) and orchestrate it from a host CPU program in Swift. It performs
an element-wise vector addition (`C = A + B`) on the GPU and verifies the result
on the CPU — all with zero external dependencies beyond the macOS SDK.

## What's inside

| File | Description |
|------|-------------|
| `Sources/MetalCompute/Kernels.metal` | The canonical Metal kernel source (MSL). |
| `Sources/MetalCompute/main.swift` | The host CPU orchestrator that compiles the kernel, stages data, dispatches the compute command, and reads back results. |
| `Package.swift` | Swift Package Manager manifest (executable target). |

## The GPU kernel

Two compute kernels are provided in Metal Shading Language:

- **`vector_add`** — Element-wise addition `C[i] = A[i] + B[i]`.
- **`vector_scale`** — Scalar multiplication `D[i] = S[i] * factor`.

Each kernel is bounds-checked against the element count and parallelized using
Metal's `[[thread_position_in_grid]]` — one GPU thread per element.

## The host orchestrator

The Swift host follows the standard Metal compute pipeline:

1. **Acquire** the system-default Metal device and a command queue.
2. **Compile** the kernel source into a `MTLLibrary` at runtime (no bundling
   step required — the source is embedded in Swift).
3. **Build** a `MTLComputePipelineState` from the target kernel function.
4. **Stage** input data — 1,048,576 floats each for vectors `A` and `B`.
5. **Allocate** GPU-accessible shared-memory buffers (leveraging Apple
   Silicon's unified memory architecture).
6. **Encode + dispatch** the compute command — one thread per element,
   threadgroup size auto-tuned to the GPU's maximum.
7. **Commit + wait** for GPU completion.
8. **Read back + verify** the result against the CPU-computed expected values.

## Requirements

- A Mac with an Apple Silicon GPU (or any Metal-capable Mac).
- macOS 13.0 (Ventura) or later.
- Xcode Command Line Tools (Swift 5.9+).

## Usage

```bash
# Clone
git clone https://github.com/jwayong/metal.git
cd metal

# Build and run
swift run MetalCompute
```

### Expected output

```
GPU device : Apple M5 Max
Supports   : unified memory = true, max threads/threadgroup = 1024
----------------------------------------
kernel     : vector_add
elements   : 1048576 (4096 KiB/buffer)
threadgroup: 1024 threads
GPU time   : 0.040 ms
CPU wait   : 2.799 ms
max error  : 0.0
sample     : a[0]=0.0, b[0]=0.0 -> c[0]=0.0
RESULT     : OK
```

## Extending it

To run the `vector_scale` kernel instead, change the function lookup in
`main.swift`:

```swift
let function = library.makeFunction(name: "vector_scale")
```

and wire the buffers accordingly (`src`, `dst`, a `factor`, and `count`).

## License

MIT
