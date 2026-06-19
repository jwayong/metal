//
//  main.swift
//  Host CPU orchestrator for a simple Metal compute kernel on Apple Silicon.
//
//  Pipeline overview:
//    1. Acquire the system-default Metal device + command queue
//    2. Compile the kernel source into a Metal library
//    3. Build a compute pipeline state (compiled kernel for this GPU)
//    4. Prepare input data on the CPU
//    5. Allocate GPU-accessible shared buffers and copy data in
//    6. Encode + dispatch the compute command
//    7. Commit the command buffer and wait for completion
//    8. Read results back to the CPU and verify correctness
//

import Foundation
import Metal

// MARK: - Metal kernel source (mirrors Kernels.metal)

let kernelSource = """
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(device const float* a    [[buffer(0)]],
                       device const float* b    [[buffer(1)]],
                       device float*       c    [[buffer(2)]],
                       constant uint&      count [[buffer(3)]],
                       uint                gid  [[thread_position_in_grid]])
{
    if (gid >= count) { return; }
    c[gid] = a[gid] + b[gid];
}

kernel void vector_scale(device const float* src    [[buffer(0)]],
                         device float*       dst    [[buffer(1)]],
                         constant float&     factor [[buffer(2)]],
                         constant uint&      count  [[buffer(3)]],
                         uint                gid    [[thread_position_in_grid]])
{
    if (gid >= count) { return; }
    dst[gid] = src[gid] * factor;
}
"""

// MARK: - 1. Acquire the GPU

guard let device = MTLCreateSystemDefaultDevice() else {
    fatalError("No Metal-capable GPU was found on this system.")
}

guard let commandQueue = device.makeCommandQueue() else {
    fatalError("Failed to create a Metal command queue.")
}

print("GPU device : \(device.name)")
print("Supports   : unified memory = \(device.hasUnifiedMemory), "
      + "max threads/threadgroup = \(device.maxThreadsPerThreadgroup.width)")

// MARK: - 2. Compile the kernel source into a Metal library

let library: MTLLibrary
do {
    library = try device.makeLibrary(source: kernelSource, options: nil)
} catch {
    fatalError("Failed to compile Metal kernels:\n\(error)")
}

guard let addFunction = library.makeFunction(name: "vector_add") else {
    fatalError("Could not find the 'vector_add' function in the library.")
}

// MARK: - 3. Build the compute pipeline state

let pipelineState: MTLComputePipelineState
do {
    pipelineState = try device.makeComputePipelineState(function: addFunction)
} catch {
    fatalError("Failed to create compute pipeline state:\n\(error)")
}

// MARK: - 4. Prepare input data on the CPU

let elementCount = 1 << 20                 // ~1,048,576 floats (~4 MiB each)
let byteCount = elementCount * MemoryLayout<Float>.size

var a = [Float](repeating: 0, count: elementCount)
var b = [Float](repeating: 0, count: elementCount)
for i in 0..<elementCount {
    a[i] = Float(i % 1000) * 0.001
    b[i] = Float((i * 7) % 1000) * 0.001
}

// MARK: - 5. Allocate GPU-accessible buffers (shared = CPU & GPU visible)

guard let bufferA = device.makeBuffer(bytes: a, length: byteCount, options: .storageModeShared),
      let bufferB = device.makeBuffer(bytes: b, length: byteCount, options: .storageModeShared),
      let bufferC = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
    fatalError("Failed to allocate Metal buffers.")
}

// The element count is passed as a small constant buffer at index 3.
var count = UInt32(elementCount)
guard let countBuffer = device.makeBuffer(bytes: &count,
                                          length: MemoryLayout<UInt32>.size,
                                          options: .storageModeShared) else {
    fatalError("Failed to allocate the count buffer.")
}

// MARK: - 6. Encode + dispatch the compute command

guard let commandBuffer = commandQueue.makeCommandBuffer(),
      let encoder = commandBuffer.makeComputeCommandEncoder() else {
    fatalError("Failed to create a command buffer / encoder.")
}

encoder.label = "vector_add encoder"
encoder.setComputePipelineState(pipelineState)
encoder.setBuffer(bufferA, offset: 0, index: 0)
encoder.setBuffer(bufferB, offset: 0, index: 1)
encoder.setBuffer(bufferC, offset: 0, index: 2)
encoder.setBuffer(countBuffer, offset: 0, index: 3)

// Pick the largest threadgroup size this kernel/GPU allows, capped by the data.
let maxThreads = pipelineState.maxTotalThreadsPerThreadgroup
let threadgroupSize = MTLSize(width: min(maxThreads, elementCount), height: 1, depth: 1)
let gridSize = MTLSize(width: elementCount, height: 1, depth: 1)

encoder.dispatchThreads(gridSize, threadsPerThreadgroup: threadgroupSize)
encoder.endEncoding()

// MARK: - 7. Commit and wait for completion

let cpuStart = DispatchTime.now()
commandBuffer.commit()
commandBuffer.waitUntilCompleted()
let cpuEnd = DispatchTime.now()

// MARK: - 8. Read back and verify

let result = bufferC.contents().bindMemory(to: Float.self, capacity: elementCount)

var maxError: Float = 0
for i in 0..<elementCount {
    let expected = a[i] + b[i]
    maxError = max(maxError, abs(result[i] - expected))
}

let cpuMs = Double(cpuEnd.uptimeNanoseconds - cpuStart.uptimeNanoseconds) / 1_000_000
let gpuMs = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1000

print("----------------------------------------")
print("kernel     : vector_add")
print("elements   : \(elementCount) (\(byteCount / 1024) KiB/buffer)")
print("threadgroup: \(threadgroupSize.width) threads")
print("GPU time   : \(String(format: "%.3f", gpuMs)) ms")
print("CPU wait   : \(String(format: "%.3f", cpuMs)) ms")
print("max error  : \(maxError)")
print("sample     : a[0]=\(a[0]), b[0]=\(b[0]) -> c[0]=\(result[0])")
print(maxError == 0 ? "RESULT     : OK" : "RESULT     : MISMATCH")
