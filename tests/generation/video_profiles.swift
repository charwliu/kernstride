// Report only the platform color spaces. The independent FFmpeg decode
// remains the source of all fixture pixels, frame numbers and timestamps.
import AVFoundation
import Foundation

enum ProfileError: Error {
    case invalidTime, missingProfile
}

let asset = AVURLAsset(url: URL(fileURLWithPath: CommandLine.arguments[1]),
                       options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
let generator = AVAssetImageGenerator(asset: asset)
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero
generator.apertureMode = .encodedPixels
if #available(macOS 15.0, *) {
    generator.dynamicRangePolicy = .matchSource
}
for value in CommandLine.arguments.dropFirst(2) {
    guard let us = Int64(value) else { throw ProfileError.invalidTime }
    let time = CMTime(value: us, timescale: 1_000_000)
    let (image, actual) = try await generator.image(at: time)
    guard actual == time else { throw ProfileError.invalidTime }
    guard let profile = image.colorSpace?.copyICCData() else { throw ProfileError.missingProfile }
    print((profile as Data).base64EncodedString())
}
