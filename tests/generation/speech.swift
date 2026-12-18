import Foundation
import KernStrideInference

@main
struct SpeechAudit {
    static func main() async throws {
        try checkSpeechMutations()
        let exe = URL(fileURLWithPath: CommandLine.arguments[1])
        let runtime = try KernstrideRuntime(speechExecutable: exe)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let output = folder.appendingPathComponent("roundtrip.wav")
        let text = "你好，欢迎使用语音识别。今天的天气很好。"
        var components = URLComponents(url: output, resolvingAgainstBaseURL: false)!
        components.host = "unrelated.invalid"
        let remote = components.url!
        for (request, expected) in [
            (InferenceRequest.recognize(audio: remote), "Invalid speech input"),
            (.synthesize(text: text, output: remote), "Invalid speech synthesis request"),
            (.cloneVoice(text: text, referenceAudio: remote), "Invalid voice cloning request"),
            (.cloneVoice(text: text, referenceAudio: output, output: remote), "Invalid voice cloning request")
        ] {
            do {
                _ = try runtime.prepare(request)
                preconditionFailure("Accepted remote file URL")
            } catch let error as InferenceError {
                precondition(error.description == expected)
            }
        }
        let clock = ContinuousClock()
        print("system", ProcessInfo.processInfo.operatingSystemVersionString)
        func report(_ stage: String, _ item: SpeechRecord, _ start: ContinuousClock.Instant) throws {
            print(stage, "elapsed", start.duration(to: clock.now))
            if item["worker_peak_rss_bytes"] != nil {
                print(stage, "worker peak RSS bytes", try speechInt(item, "worker_peak_rss_bytes"))
            }
        }
        let start = clock.now
        var pcm = SynthesisCheck()
        for try await event in runtime.events(.synthesize(text: text)) {
            let first = pcm.samples.isEmpty
            let item = try speechRecord(event)
            try pcm.accept(item)
            if pcm.done {
                try report("stream", item, start)
                print("voice", item["voice"] as! String)
            }
            if first {
                print("first PCM", start.duration(to: clock.now))
                try await Task.sleep(for: .milliseconds(150))
            }
        }
        precondition(pcm.done)
        let writing = clock.now
        var file = SynthesisCheck(output: output)
        for try await event in runtime.events(.synthesize(text: text, output: output)) {
            let item = try speechRecord(event)
            try file.accept(item)
            try report("file", item, writing)
        }
        precondition(file.done && file.rate == pcm.rate && file.samples == pcm.samples)
        let wav = try Data(contentsOf: output)
        let input = InferenceRequest.recognize(audio: output)
        let info = try runtime.audioFormat(input)
        precondition(info.audio_frames == pcm.samples.count/2 && info.sample_rate == pcm.rate && info.channels == 1)
        print("audio seconds", Double(info.audio_frames) / Double(info.sample_rate), "sample rate", info.sample_rate)
        var transcript = TranscriptCheck(duration: (pcm.samples.count / 2 * 1000000 + pcm.rate / 2) / pcm.rate)
        let asr = clock.now
        for try await event in runtime.events(input) {
            if transcript.text.isEmpty { print("first segment", asr.duration(to: clock.now)) }
            let item = try speechRecord(event)
            try transcript.accept(item)
            if transcript.done { try report("recognition", item, asr) }
        }
        print(transcript.text, "round trip", start.duration(to: clock.now))
        precondition(transcript.done && transcript.text.filter(\.isLetter) == text.filter(\.isLetter))
        do {
            for try await _ in runtime.events(.synthesize(text: text, output: output)) {}
            fatalError("replaced existing file")
        } catch is InferenceError {}
        let original = try Data(contentsOf: output)
        precondition(original == wav)
    }
}
