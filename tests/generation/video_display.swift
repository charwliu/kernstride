// Apply the platform display filter to independently calibrated sRGB frames.
// This helper receives no movie, sample times, or native patch exports.
import CoreGraphics
import Foundation

enum DisplayError: Error { case invalidGeometry, invalidFrame }

struct Display: Decodable {
    let width, height, columns, rows, count: Int
    let left, top, cropWidth, cropHeight: CGFloat
    let a, b, c, d: CGFloat
}

let root = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let config = try Data(contentsOf: root.appendingPathComponent("display.json"))
let g = try JSONDecoder().decode(Display.self, from: config)
guard [g.width, g.height, g.columns, g.rows].allSatisfy({ (1...8192).contains($0) }),
      let space = CGColorSpace(name: CGColorSpace.sRGB) else { throw DisplayError.invalidGeometry }
let layout = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue

func draw(_ index: Int) throws {
    let bytes = try Data(contentsOf: root.appendingPathComponent("\(index).bgra"), options: .mappedIfSafe)
    guard bytes.count == g.columns*g.rows*4,
          let provider = CGDataProvider(data: bytes as CFData),
          let image = CGImage(width: g.columns, height: g.rows, bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: g.columns*4, space: space, bitmapInfo: CGBitmapInfo(rawValue: layout),
                              provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent),
          let ctx = CGContext(data: nil, width: g.width, height: g.height, bitsPerComponent: 8,
                              bytesPerRow: g.width*4, space: space, bitmapInfo: layout),
          let output = ctx.data else { throw DisplayError.invalidFrame }
    memset(output, 255, g.width*g.height*4)
    // Convert the centered, top-left track mapping to Quartz coordinates.
    ctx.translateBy(x: CGFloat(g.width)/2, y: CGFloat(g.height)/2)
    ctx.concatenate(CGAffineTransform(a: g.a, b: -g.b, c: -g.c, d: g.d, tx: 0, ty: 0))
    let aperture = CGRect(x: -g.cropWidth/2, y: -g.cropHeight/2, width: g.cropWidth, height: g.cropHeight)
    if g.cropWidth != CGFloat(g.columns) || g.cropHeight != CGFloat(g.rows) {
        ctx.clip(to: aperture)
    }
    ctx.draw(image, in: CGRect(x: aperture.minX-g.left, y: aperture.maxY+g.top-CGFloat(g.rows),
                               width: CGFloat(g.columns), height: CGFloat(g.rows)))
    FileHandle.standardOutput.write(Data(bytes: output, count: g.width*g.height*4))
}

for index in 0..<g.count {
    try autoreleasepool { try draw(index) }
}
