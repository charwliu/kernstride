// Run with an installed zh-CN ASR asset, CustomVoice and Base checkpoints.
// Only synthesized voice samples are used by this round-trip test.
import Foundation
import KernStrideInference

@main
struct QwenSpeechAudit {
    // Reuse the real weights, changing only a private copy of the configuration.
    static func checkOptions(_ exe: URL, _ source: URL, _ dir: URL) async throws {
        let snapshot = dir.appendingPathComponent("custom")
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: false)
        for file in try FileManager.default.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
            where file.lastPathComponent != "config.json" {
            try FileManager.default.createSymbolicLink(at: snapshot.appendingPathComponent(file.lastPathComponent),
                                                      withDestinationURL: file)
        }
        let data = try Data(contentsOf: source.appendingPathComponent("config.json"))
        var config = try JSONSerialization.jsonObject(with: data) as! [String:Any]
        var talker = config["talker_config"] as! [String:Any]
        var languages = talker["codec_language_id"] as! [String:Int]
        languages.removeValue(forKey: "english")
        talker["codec_language_id"] = languages
        let voices = talker["spk_id"] as! [String:Int]
        func open(_ voice: String) throws -> KernstrideRuntime {
            talker["spk_id"] = [voice: voices["vivian"]!]
            config["talker_config"] = talker
            try JSONSerialization.data(withJSONObject: config).write(to: snapshot.appendingPathComponent("config.json"))
            return try KernstrideRuntime(executable: exe, checkpoint: snapshot)
        }
        do {
            _ = try open("clone")
            fatalError("Accepted reserved preset voice")
        } catch is InferenceError {}
        let model = try open("Vivian")
        do {
            _ = try model.resources(.synthesize(text: "hello", locale: "en-US", voice: "Vivian"))
            fatalError("Accepted missing language")
        } catch is InferenceError {}
        var check = SynthesisCheck(mode: "custom_voice", voice: "Vivian")
        for try await event in model.events(.synthesize(text: "你好", locale: "zh-CN", voice: "VIVIAN")) {
            try check.accept(speechRecord(event))
        }
        precondition(check.done)
    }

    static func main() async throws {
        try checkSpeechMutations()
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
        try await checkOptions(exe, URL(fileURLWithPath: argv[2]), dir)
        let reference = dir.appendingPathComponent("voice.wav")
        let phrase = "你好，欢迎使用语音识别。"
        let target = "今天的天气很好，我们一起去公园。"
        var referenceCheck = SynthesisCheck(output: reference)
        for try await event in system.events(.synthesize(text: phrase, output: reference)) {
            try referenceCheck.accept(speechRecord(event))
        }
        precondition(referenceCheck.done)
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
        var pcm = SynthesisCheck(mode: "custom_voice", voice: "vivian", generation: 1)
        for try await event in custom.events(.synthesize(text: target, locale: "ZH-CN", voice: "Vivian")) {
            try pcm.accept(speechRecord(event))
        }
        precondition(pcm.done)
        print("CustomVoice PCM frames", pcm.samples.count / 2)
        var repeated = [Data]()
        for n in 2...3 {
            let output = dir.appendingPathComponent("repeat-\(n).wav")
            var file = SynthesisCheck(mode: "custom_voice", voice: "vivian", output: output, generation: n)
            for try await event in custom.events(.synthesize(text: target, voice: "Vivian", output: output)) {
                try file.accept(speechRecord(event))
            }
            precondition(file.done)
            repeated.append(try Data(contentsOf: output))
        }
        precondition(repeated[0] == repeated[1])
        var automatic: Data?
        for (mode, transcript, locale) in [("icl", phrase, "zh-cn"), ("icl-auto", "", "zh-CN"),
                                           ("icl-auto", "", "zh"), ("icl-auto", "", "zh_CN"),
                                           ("icl-auto", "", "zh-Hans-CN")] {
            let out = dir.appendingPathComponent(mode + "-" + locale + ".wav")
            var file = SynthesisCheck(mode: mode, voice: "clone", output: out)
            let request = InferenceRequest.cloneVoice(text: target, referenceAudio: reference,
                                                       referenceText: transcript, locale: locale, output: out)
            for try await event in base.events(request) {
                try file.accept(speechRecord(event))
            }
            precondition(file.done)
            if mode == "icl-auto" {
                let bytes = try Data(contentsOf: out)
                if let automatic {
                    precondition(automatic == bytes, "Equivalent locales selected different reference audio")
                    continue
                }
                automatic = bytes
            }
            var result = TranscriptCheck(duration: (file.samples.count / 2 * 1000000 + file.rate / 2) / file.rate)
            for try await event in system.events(.recognize(audio: out)) {
                try result.accept(speechRecord(event))
            }
            print(mode, result.text)
            precondition(result.done && result.text.filter(\.isLetter) == target.filter(\.isLetter))
        }
    }
}
