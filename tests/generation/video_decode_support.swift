// Test only: check both exact timestamps of the two-frame 25 fps fixtures
// on the original asset, independently of the worker's composition.
import AVFoundation
import Foundation

for path in CommandLine.arguments.dropFirst() {
    let asset = AVURLAsset(url: URL(fileURLWithPath: path))
    let generator = AVAssetImageGenerator(asset: asset)
    generator.apertureMode = .encodedPixels
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = .zero
    do {
        for index in 0...1 {
            let time = CMTime(value: Int64(index), timescale: 25)
            let (_, actual) = try await generator.image(at: time)
            guard actual == time else { exit(1) }
        }
        print("decoded")
    } catch let error as AVError where [.decodeFailed, .decoderNotFound, .noSourceTrack].contains(error.code) {
        print("unavailable")
    }
}
