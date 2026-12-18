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
        let start = clock.now
        var pcm = SynthesisCheck()
        for try await event in runtime.events(.synthesize(text: text)) {
            let first = pcm.samples.isEmpty
            try pcm.accept(speechRecord(event))
            if first {
                print("first PCM", start.duration(to: clock.now))
                try await Task.sleep(for: .milliseconds(150))
            }
        }
        precondition(pcm.done)
        var file = SynthesisCheck(output: output)
        for try await event in runtime.events(.synthesize(text: text, output: output)) {
            try file.accept(speechRecord(event))
        }
        precondition(file.done && file.rate == pcm.rate && file.samples == pcm.samples)
        let wav = try Data(contentsOf: output)
        let input = InferenceRequest.recognize(audio: output)
        let info = try runtime.audioFormat(input)
        precondition(info.audio_frames == pcm.samples.count/2 && info.sample_rate == pcm.rate && info.channels == 1)
        var transcript = TranscriptCheck(duration: (pcm.samples.count / 2 * 1000000 + pcm.rate / 2) / pcm.rate)
        let asr = clock.now
        for try await event in runtime.events(input) {
            if transcript.text.isEmpty { print("first segment", asr.duration(to: clock.now)) }
            try transcript.accept(speechRecord(event))
        }
        print(transcript.text, "recognition", asr.duration(to: clock.now))
        precondition(transcript.done && transcript.text.filter(\.isLetter) == text.filter(\.isLetter))
        do {
            for try await _ in runtime.events(.synthesize(text: text, output: output)) {}
            fatalError("replaced existing file")
        } catch is InferenceError {}
        let original = try Data(contentsOf: output)
        precondition(original == wav)
    }
}
