// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "MetalCompute",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(
            name: "MetalCompute",
            path: "Sources/MetalCompute",
            exclude: ["Kernels.metal"]  // compiled at runtime from embedded source
        )
    ]
)
