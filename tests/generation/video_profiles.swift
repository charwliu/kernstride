// Only the synthetic calibration movie produces RGB samples. The fixture
// supplies ICC profiles, never reference pixels or native patch data.
import AVFoundation
import Foundation

enum ProfileError: Error {
    case invalidTime, missingProfile, ramp
}

func generator(_ url: URL, composition: Bool) async throws -> AVAssetImageGenerator {
    let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw ProfileError.missingProfile
    }
    let gen: AVAssetImageGenerator
    if composition {
        let selection = AVMutableComposition()
        guard let dest = selection.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)
            else { throw ProfileError.ramp }
        try dest.insertTimeRange(try await track.load(.timeRange), of: track, at: .zero)
        gen = AVAssetImageGenerator(asset: selection)
    } else {
        gen = AVAssetImageGenerator(asset: asset)
    }
    gen.requestedTimeToleranceBefore = .zero
    gen.requestedTimeToleranceAfter = .zero
    gen.apertureMode = composition ? .cleanAperture : .encodedPixels
    if #available(macOS 15.0, *) {
        let hdr = try await track.load(.mediaCharacteristics).contains(.containsHDRVideo)
        gen.dynamicRangePolicy = hdr ? .forceSDR : .matchSource
    }
    return gen
}

let args = CommandLine.arguments
let source = try await generator(URL(fileURLWithPath: args[1]), composition: false)
let prores444 = args.count > 4 && args[4] == "--prores444"
let prores422 = args.count > 4 && args[4] == "--prores422"
for value in args.dropFirst(prores444 || prores422 ? 5 : 4) {
    guard let us = Int64(value) else { throw ProfileError.invalidTime }
    let time = CMTime(value: us, timescale: 1_000_000)
    let (image, actual) = try await source.image(at: time)
    guard actual == time else { throw ProfileError.invalidTime }
    guard let profile = image.colorSpace?.copyICCData() else { throw ProfileError.missingProfile }
    print((profile as Data).base64EncodedString())
}
if args[2] != "-" {
    let ramp = try await generator(URL(fileURLWithPath: args[2]), composition: true)
    guard let pages = Int(args[3]), pages > 0 else { throw ProfileError.ramp }
    for page in 0..<pages {
        let time = CMTime(value: Int64(page), timescale: 1)
        let (image, actual) = try await ramp.image(at: time)
        guard actual == time else { throw ProfileError.invalidTime }
        let w = 448, h = 192
        guard image.width == w, image.height == h, let space = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: 4*w, space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
              let bytes = ctx.data else { throw ProfileError.ramp }
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        var table = Data()
        for y in stride(from: 4, to: h, by: 8) {
            if prores422 {
                // Each synthetic block has a guard block on either side.
                for x in stride(from: 16, through: w-32, by: 48) {
                    for row in y-4..<y+4 {
                        for col in x..<x+16 {
                            table.append(Data(bytes: bytes + 4*(row*w+col), count: 3))
                        }
                    }
                }
                continue
            }
            for x in stride(from: 4, to: w, by: 8) {
                if prores444 {
                    for row in y-4..<y+4 {
                        table.append(Data(bytes: bytes + 4*(row*w+x-4), count: 32))
                    }
                    continue
                }
                // Preserve all four luma positions within a 4:2:0 cell.
                for row in y...y+1 {
                    for col in x...x+1 {
                        table.append(Data(bytes: bytes + 4*(row*w+col), count: 3))
                    }
                }
            }
        }
        print(table.base64EncodedString())
    }
}
