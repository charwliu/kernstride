import Foundation
import KernStrideInference

public enum InferenceRequest: Sendable {
    case chat(ChatRequest)
    case generate(ImageRequest)
    case edit(ImageRequest)
    case recognize(audio: URL, locale: String = "zh-CN")
    case synthesize(text: String, locale: String = "zh-CN", voice: String = "",
                    speed: Double = 1, output: URL? = nil)
    case cloneVoice(text: String, referenceAudio: URL, referenceText: String = "",
                    locale: String = "zh-CN", output: URL? = nil)
}

public struct ImageRequest: Sendable {
    public var output: String
    public var prompt: String
    public var negativePrompt = ""
    public var images: [String] = []
    public var width: UInt32 = 1024
    public var height: UInt32 = 1024
    public var referenceResolution: UInt32 = 1024
    public var steps: UInt32 = 40
    public var sigmas: [Float] = []
    public var noisePath = ""
    public var guidance: Float = 1
    public var rgba = false
    public var seed: UInt64 = 0

    public init(output: String, prompt: String) {
        self.output = output
        self.prompt = prompt
    }

    func prepare(_ model: OpaquePointer, edit: Bool) throws -> OpaquePointer {
        var storage: [UnsafeMutablePointer<CChar>] = []
        defer { for p in storage { free(p) } }
        func copy(_ s: String) throws -> UnsafePointer<CChar> {
            guard !s.utf8.contains(0), let p = strdup(s) else { throw InferenceError("Invalid image string") }
            storage.append(p)
            return UnsafePointer(p)
        }
        var r = KSImageRequest()
        r.output = try copy(output)
        r.prompt = try copy(prompt)
        r.negative_prompt = try copy(negativePrompt)
        r.noise_f32 = try copy(noisePath)
        r.width = width
        r.height = height
        r.steps = steps
        r.reference_resolution = referenceResolution
        r.rgba = rgba ? 1 : 0
        r.guidance = guidance
        r.seed = seed
        let paths: [UnsafePointer<CChar>?] = try images.map { try copy($0) }
        let p = paths.withUnsafeBufferPointer { refs in
            sigmas.withUnsafeBufferPointer { schedule in
                r.images = refs.baseAddress
                r.image_count = refs.count
                r.sigmas = schedule.baseAddress
                r.sigma_count = schedule.count
                let task = edit ? KS_IMAGE_EDIT : KS_IMAGE_GENERATE
                return ks_prepare(model, task, nil, &r)
            }
        }
        guard let p else { throw InferenceError.current() }
        return p
    }
}
