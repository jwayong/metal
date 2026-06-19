//
//  Kernels.metal
//  Canonical Metal Shader Language (MSL) source for the compute example.
//
//  NOTE: `main.swift` embeds an identical copy of this source and compiles it
//  at runtime via `device.makeLibrary(source:options:)` so the project runs
//  with zero bundling/resource configuration. Edit either copy; keep them in
//  sync, or switch `main.swift` to load this file from disk if you prefer a
//  single source of truth.
//

#include <metal_stdlib>
using namespace metal;

/// Element-wise vector addition: C = A + B.
///
/// - Parameters:
///   - a:     input buffer (float), index 0
///   - b:     input buffer (float), index 1
///   - c:     output buffer (float), index 2
///   - count: number of elements, index 3 (constant address space)
kernel void vector_add(device const float* a    [[buffer(0)]],
                       device const float* b    [[buffer(1)]],
                       device float*       c    [[buffer(2)]],
                       constant uint&      count [[buffer(3)]],
                       uint                gid  [[thread_position_in_grid]])
{
    // Bounds check — the grid may be padded beyond the data length.
    if (gid >= count) {
        return;
    }
    c[gid] = a[gid] + b[gid];
}

/// Scale every element of `src` by `factor` into `dst`.
///
/// - Parameters:
///   - src:    input buffer (float), index 0
///   - dst:    output buffer (float), index 1
///   - factor: scalar multiplier, index 2 (constant address space)
///   - count:  number of elements, index 3 (constant address space)
kernel void vector_scale(device const float* src    [[buffer(0)]],
                         device float*       dst    [[buffer(1)]],
                         constant float&     factor [[buffer(2)]],
                         constant uint&      count  [[buffer(3)]],
                         uint                gid    [[thread_position_in_grid]])
{
    if (gid >= count) {
        return;
    }
    dst[gid] = src[gid] * factor;
}
