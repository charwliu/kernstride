import Foundation
import KernStrideInference

@main
struct SpeechAudit {
    static func main() async throws {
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
        var samples = Data()
        var hz = 0
        var ends = 0
        for try await event in runtime.events(.synthesize(text: text)) {
            let o = try JSONSerialization.jsonObject(with: event) as! [String: Any]
            if o["type"] as? String == "speech.completed" {
                precondition(o["frames"] as? Int == samples.count / 2)
                ends += 1
                continue
            }
            if samples.isEmpty { print("first PCM", start.duration(to: clock.now)) }
            precondition(o["type"] as? String == "speech.audio" && ends == 0)
            precondition(o["start_frame"] as? Int == samples.count / 2)
            let pcm = Data(base64Encoded: o["audio"] as! String)!
            precondition(pcm.count == (o["frames"] as! Int) * 2 && pcm.count <= 8192)
            if hz == 0 { hz = o["sample_rate"] as! Int }
            precondition(o["sample_rate"] as? Int == hz && o["channels"] as? Int == 1)
            samples.append(pcm)
            if samples.count == pcm.count { try await Task.sleep(for: .milliseconds(150)) }
        }
        precondition(ends == 1 && !samples.isEmpty)
        for try await _ in runtime.events(.synthesize(text: text, output: output)) { ends += 1 }
        let wav = try Data(contentsOf: output)
        precondition(ends == 2 && wav.dropFirst(44) == samples)
        let input = InferenceRequest.recognize(audio: output)
        let info = try runtime.audioFormat(input)
        precondition(info.audio_frames == samples.count/2 && info.sample_rate == hz && info.channels == 1)
        let duration = Double(info.audio_frames) / Double(hz)
        print("audio seconds", duration, "sample rate", hz)
        var transcript = ""
        let asr = clock.now
        for try await event in runtime.events(input) {
            let o = try JSONSerialization.jsonObject(with: event) as! [String: Any]
            if o["type"] as? String == "speech.segment" {
                if transcript.isEmpty { print("first segment", asr.duration(to: clock.now)) }
                let from = o["start_us"] as! Int, to = o["end_us"] as! Int
                precondition(from >= 0 && to > from && Double(to) <= duration * 1e6 + 50000)
                transcript += o["text"] as! String
            } else {
                precondition(o["type"] as? String == "speech.completed" && o["text"] as? String == transcript)
                ends += 1
            }
        }
        print(transcript, "recognition", asr.duration(to: clock.now))
        precondition(ends == 3 && transcript.filter(\.isLetter) == text.filter(\.isLetter))
        do {
            for try await _ in runtime.events(.synthesize(text: text, output: output)) {}
            fatalError("replaced existing file")
        } catch is InferenceError {}
        let original = try Data(contentsOf: output)
        precondition(original == wav)
    }
}
