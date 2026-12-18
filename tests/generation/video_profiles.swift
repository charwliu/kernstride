// Report color profiles and synthetic transfer tables. The independent FFmpeg decode
// remains the source of all fixture pixels, frame numbers and timestamps.
import AVFoundation
import Foundation
import VideoToolbox

enum ProfileError: Error {
    case invalidTime, missingProfile, ramp
}

// Calibrate only a synthetic ramp. No pixel from the asset or native
// export enters this table. CoreVideo rounds each YCbCr channel separately.
func neutralRamp(_ matrix: CFString, _ space: CGColorSpace) throws -> Data {
    let w = 256, h = 16
    var storage: CVPixelBuffer?
    let options = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
    guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                              options, &storage) == kCVReturnSuccess, let buffer = storage,
          CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else { throw ProfileError.ramp }
    let values = (0..<w).map { UInt8($0) }
    for y in 0..<h {
        let row = CVPixelBufferGetBaseAddressOfPlane(buffer, 0)! + y * CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        values.withUnsafeBytes { row.copyMemory(from: $0.baseAddress!, byteCount: w) }
    }
    memset(CVPixelBufferGetBaseAddressOfPlane(buffer, 1), 128, CVPixelBufferGetBytesPerRowOfPlane(buffer, 1) * h/2)
    CVPixelBufferUnlockBaseAddress(buffer, [])
    CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, matrix, .shouldPropagate)
    var sample: CGImage?
    guard VTCreateCGImageFromCVPixelBuffer(buffer, options: nil, imageOut: &sample) == noErr,
          let image = sample?.copy(colorSpace: space),
          let destination = CGColorSpace(name: CGColorSpace.sRGB),
          let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: 4*w, space: destination,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
          let bytes = context.data else { throw ProfileError.ramp }
    context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    return Data(bytes: bytes, count: 4*w)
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
    guard let space = image.colorSpace, let profile = space.copyICCData() else { throw ProfileError.missingProfile }
    let sd = try neutralRamp(kCVImageBufferYCbCrMatrix_ITU_R_601_4, space)
    let hd = try neutralRamp(kCVImageBufferYCbCrMatrix_ITU_R_709_2, space)
    print((profile as Data).base64EncodedString(), sd.base64EncodedString(), hd.base64EncodedString())
}
