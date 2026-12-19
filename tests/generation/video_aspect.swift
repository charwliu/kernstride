// Read only format metadata for the selected track. The reference derives
// the clock, aperture, track matrix and decoded pixels independently.
import AVFoundation
import Foundation

enum AspectError: Error { case invalidTrack, missingFormat }

do {
    let args = CommandLine.arguments
    let asset = AVURLAsset(url: URL(fileURLWithPath: args[1]))
    let tracks = try await asset.loadTracks(withMediaType: .video)
    guard let id = UInt32(args[2]),
          let track = tracks.first(where: { UInt32(bitPattern: $0.trackID) == id }) else {
        throw AspectError.invalidTrack
    }
    let formats = try await track.load(.formatDescriptions)
    guard !formats.isEmpty else { throw AspectError.missingFormat }
    for format in formats {
        let info = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_PixelAspectRatio)
            as? NSDictionary
        let h = (info?[kCMFormatDescriptionKey_PixelAspectRatioHorizontalSpacing] as? NSNumber)?.int64Value ?? 0
        let v = (info?[kCMFormatDescriptionKey_PixelAspectRatioVerticalSpacing] as? NSNumber)?.int64Value ?? 0
        print(h > 0 && v > 0 ? "\(h)/\(v)" : "1/1")
    }
} catch {
    FileHandle.standardError.write(Data("Cannot read video pixel aspect: \(error)\n".utf8))
    exit(1)
}
