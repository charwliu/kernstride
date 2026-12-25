// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "KernStrideSpeechText",
    products: [.library(name: "KernStrideSpeechText", targets: ["KernStrideSpeechText"])],
    targets: [
        .target(name: "KernStrideSpeechText"),
        .testTarget(name: "KernStrideSpeechTextTests", dependencies: ["KernStrideSpeechText"]),
    ]
)
