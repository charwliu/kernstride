// Run with an installed zh-CN ASR asset, CustomVoice and Base checkpoints.
// Only synthesized voice samples are used by this round-trip test.
import Foundation
import KernStrideInference

@main
struct QwenSpeechAudit {
    static func main() async throws {
        let argv = CommandLine.arguments
        precondition(argv.count == 4)
        let exe = URL(fileURLWithPath: argv[1])
        let system = try KernstrideRuntime(speechExecutable: exe)
        let custom = try KernstrideRuntime(executable: exe, checkpoint: URL(fileURLWithPath: argv[2]))
        let base = try KernstrideRuntime(executable: exe, checkpoint: URL(fileURLWithPath: argv[3]))
        for runtime in [custom, base] {
            let info = try JSONSerialization.jsonObject(with: runtime.descriptor) as! [String:Any]
            precondition(info["backend"] as? String == "metal-tensor")
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let reference = dir.appendingPathComponent("voice.wav")
        let phrase = "你好，欢迎使用语音识别。"
        let target = "今天的天气很好，我们一起去公园。"
        for try await _ in system.events(.synthesize(text: phrase, output: reference)) {}
        let clone = InferenceRequest.cloneVoice(text: target, referenceAudio: reference, referenceText: phrase)
        let invalid: [(KernstrideRuntime, InferenceRequest)] = [
            (system, clone), (custom, clone), (base, .synthesize(text: target)),
            (custom, .synthesize(text: target, voice: "missing")),
            (custom, .synthesize(text: target, locale: "xx-YY")),
            (base, .cloneVoice(text: target, referenceAudio: reference, locale: "xx-YY")),
            (custom, .synthesize(text: target, speed: 1.5)),
            (base, .cloneVoice(text: target, referenceAudio: dir.appendingPathComponent("missing.wav")))
        ]
        for (backend, request) in invalid {
            do {
                _ = try backend.resources(request)
                fatalError("Invalid request accepted")
            } catch is InferenceError {}
        }
        let audio = try base.audioFormat(clone)
        precondition(audio.audio_frames > audio.sample_rate && audio.channels == 1)
        var frames = 0
        var ends = 0
        for try await event in custom.events(.synthesize(text: target, locale: "ZH-CN", voice: "Vivian")) {
            let item = try JSONSerialization.jsonObject(with: event) as! [String:Any]
            precondition(item["sample_rate"] as? Int == 24000 && item["channels"] as? Int == 1)
            if item["type"] as? String == "speech.completed" {
                precondition(item["frames"] as? Int == frames && item["voice"] as? String == "vivian")
                ends += 1
            } else {
                precondition(item["start_frame"] as? Int == frames && ends == 0)
                let pcm = Data(base64Encoded: item["audio"] as! String)!
                precondition(pcm.count / 2 == item["frames"] as? Int)
                frames += pcm.count / 2
            }
        }
        precondition(ends == 1 && frames > 0)
        print("CustomVoice PCM frames", frames)
        var repeated = [Data]()
        for n in 2...3 {
            let output = dir.appendingPathComponent("repeat-\(n).wav")
            for try await event in custom.events(.synthesize(text: target, voice: "Vivian", output: output)) {
                let item = try JSONSerialization.jsonObject(with: event) as! [String:Any]
                precondition(item["worker_generation"] as? Int == n)
                let bytes = item["device_bytes"] as! Int
                precondition(bytes > 0 && (item["device_peak_bytes"] as! Int) >= bytes)
            }
            repeated.append(try Data(contentsOf: output))
        }
        precondition(repeated[0] == repeated[1])
        for (mode, transcript) in [("icl", phrase), ("icl-auto", "")] {
            let out = dir.appendingPathComponent(mode + ".wav")
            var completed = 0
            let request = InferenceRequest.cloneVoice(text: target, referenceAudio: reference,
                                                       referenceText: transcript, locale: "zh-cn", output: out)
            for try await event in base.events(request) {
                let item = try JSONSerialization.jsonObject(with: event) as! [String:Any]
                precondition(item["type"] as? String == "speech.completed" && item["mode"] as? String == mode)
                precondition(item["sample_rate"] as? Int == 24000)
                completed += 1
            }
            precondition(completed == 1)
            var result = ""
            for try await event in system.events(.recognize(audio: out)) {
                let item = try JSONSerialization.jsonObject(with: event) as! [String:Any]
                if item["type"] as? String == "speech.completed" { result = item["text"] as! String }
            }
            print(mode, result)
            precondition(result.filter(\.isLetter) == target.filter(\.isLetter))
        }
    }
}
