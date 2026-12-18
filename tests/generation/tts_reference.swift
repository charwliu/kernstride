import AudioCommon
import MLX
import Foundation

private var tracing = false
private var cachedStep = false
private var profile = false
private var last: UInt64 = 0
func capture(_ name: String, _ x: MLXArray) {
    if cachedStep && !name.hasSuffix("Step") { return }
    if profile {
        eval(x)
        print("layer", name, Double(DispatchTime.now().uptimeNanoseconds - last)/1e6)
        last = DispatchTime.now().uptimeNanoseconds
    }
    guard tracing else { return }
    let values = x.asType(.float32).asArray(Float.self)
    try! values.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: name)) }
}

@main struct Reference {
    static func main() throws {
        let args = CommandLine.arguments
        // Darwin O_EXLOCK shares the advisory lock used by model_lock.hpp.
        let path = "/private/tmp/kernstride-real-model-\(geteuid()).lock"
        let fd = open(path, O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_EXLOCK, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { close(fd) }
        var lockInfo = stat()
        guard fstat(fd, &lockInfo) == 0, lockInfo.st_uid == geteuid(), lockInfo.st_nlink == 1,
              lockInfo.st_mode & S_IFMT == S_IFREG else { throw POSIXError(.EACCES) }
        let root = URL(fileURLWithPath: args[1])
        let config = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("config.json"))) as! [String:Any]
        let base = config["tts_model_type"] as? String == "base"
        let codec = root.appendingPathComponent("speech_tokenizer")
        let model = try Qwen3TTSModel.fromLocal(modelDirectory: root, tokenizerDirectory: codec)
        let samples = try AudioFileLoader.load(url: URL(fileURLWithPath: args[2]), targetSampleRate: 24000)
        let encoder = SpeechTokenizerEncoder(config: model.config.speechTokenizerDecoder)
        try TTSWeightLoader.loadSpeechTokenizerEncoderWeights(into: encoder, from: codec)
        let ids = MLXArray([Int32(151644),77091,198,151671,151672,151673,151671,151672,198,77091]).reshaped(1,10)
        let embeds = model.talker.embedText(ids).asType(.float32)
        let first = model.talker.embedCodec(MLXArray([Int32(2149)])).reshaped(1,1,2048).asType(.float32)
        let cp = concatenated([embeds[0..., 9..., 0...], first], axis: 1)
        let codes = encoder.encode(samples: samples).transposed(0,2,1).asType(.float32)
        let window = codes[0..., 0..<min(24,codes.dim(1)), 0...].transposed(0,2,1).asType(.int32)
        let mel = SpeakerMel.compute(audio: samples)
        tracing = true
        capture("samples",MLXArray(samples)); capture("input",embeds); capture("cp",cp); capture("mel",mel)
        capture("window",window.transposed(0,2,1)); capture("codes",codes)
        var times: [String:[Double]] = [:]
        var warmup = false
        func measure(_ label: String,_ body: ()->MLXArray) {
            let t = DispatchTime.now().uptimeNanoseconds
            last = t
            let y = body()
            eval(y)
            let elapsed = DispatchTime.now().uptimeNanoseconds - t
            if tracing { capture(label,y) }
            else if !profile && !warmup {
                times[label, default: []].append(Double(elapsed)/1e6)
                if times[label]!.count == 5 { print("median_ms", label, times[label]!.sorted()[2]) }
            }
        }
        for iteration in 0...11 {
            tracing = iteration == 0
            warmup = iteration == 1
            profile = iteration > 6
            measure("projection") { model.talker.embedText(ids) }
            measure("talk") { model.talker(inputsEmbeds: embeds,offset: MLXArray(Int32(0))).0 }
            measure("predict") { model.codePredictor(inputsEmbeds: cp,groupIndex: 0).0 }
            if base { measure("speaker") { model.speakerEncoder(SpeakerMel.compute(audio: samples)) } }
            measure("encode") { encoder.encode(samples: samples).transposed(0,2,1) }
            measure("pcm") { model.codecDecoder(window) }
            if profile { continue }
            profile = false
            tracing = false
            let (_,_,talkCache) = model.talker(inputsEmbeds: embeds, offset: MLXArray(Int32(0)))
            let (_,cpCache) = model.codePredictor(inputsEmbeds: cp, groupIndex: 0)
            for (k,v) in talkCache + cpCache { eval(k,v) }
            eval(first)
            tracing = iteration == 0
            cachedStep = true
            measure("talkStep") { model.talker(inputsEmbeds: first, offset: MLXArray(Int32(10)), cache: talkCache).0 }
            measure("predictStep") { model.codePredictor(inputsEmbeds: first, groupIndex: 1, cache: cpCache).0 }
            cachedStep = false
        }
    }
}
