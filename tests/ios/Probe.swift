import SwiftUI
import Foundation
import os
import KernStrideTTS

private final class Capture {
    let start = ProcessInfo.processInfo.systemUptime
    var first: Double?
    var pcm = Data()
    var lag: Double = 0
    var stop = false
    var peak: Float = 0
    var nextProgress = 0
}

private func verify() -> String {
    let directory = URL.documentsDirectory
    print("Starting speech probe")
    fflush(nil)
    var error = [CChar](repeating: 0, count: 1024)
    let start = ProcessInfo.processInfo.systemUptime
    let precision = CommandLine.arguments.contains("--bf16") ? KS_TTS_BF16 : KS_TTS_INT8
    guard let session = ks_tts_open(directory.appending(path: "model").path, precision, &error, error.count) else {
        return "FAIL open " + String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
    defer { ks_tts_close(session) }
    let passage = CommandLine.arguments.contains("--long")
        ? "清晨，阳光透过窗户照进书房。打开一本喜欢的书，慢慢地读下去。遇到有意思的段落，可以先记下来，稍后再回头看看。"
        : "你好，欢迎使用语音朗读。"
    var baseline = Data()
    var report = "bits=\(precision.rawValue) available=\(os_proc_available_memory()) load=\(ProcessInfo.processInfo.systemUptime - start)"
    for (index, language) in ["chinese", "english", "chinese"].enumerated() {
        let capture = Capture()
        capture.stop = index == 1
        let text = language == "chinese" ? passage : "This is a cancellation test."
        let result = withExtendedLifetime(capture) {
            ks_tts_speak(session, text, language, "vivian", { context, samples, count in
                guard let context, let samples, count > 0 else { return 1 }
                let output = Unmanaged<Capture>.fromOpaque(context).takeUnretainedValue()
                let now = ProcessInfo.processInfo.systemUptime - output.start
                if let first = output.first {
                    output.lag = max(output.lag, now - first - Double(output.pcm.count) / 96000)
                } else {
                    output.first = now
                }
                for value in UnsafeBufferPointer(start: samples, count: count) {
                    guard value.isFinite else { return 1 }
                    output.peak = max(output.peak, abs(value))
                }
                output.pcm.append(Data(bytes: samples, count: count * MemoryLayout<Float>.size))
                if output.pcm.count >= output.nextProgress {
                    print("PCM seconds=\(Double(output.pcm.count) / 96000) elapsed=\(now) lag=\(output.lag)")
                    fflush(nil)
                    output.nextProgress += 96000 * 5
                }
                return output.stop ? 1 : 0
            }, Unmanaged.passUnretained(capture).toOpaque(), &error, error.count)
        }
        let elapsed = ProcessInfo.processInfo.systemUptime - capture.start
        let duration = Double(capture.pcm.count) / 96000
        report += "\n\(index) status=\(result) first=\(capture.first ?? -1) seconds=\(duration) elapsed=\(elapsed) lag=\(capture.lag) peak=\(capture.peak) available=\(os_proc_available_memory())"
        guard result == (capture.stop ? 1 : 0), capture.first != nil, capture.peak > 0.001,
              capture.stop || duration > 0.5 else { return "FAIL \(report) " + String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self) }
        if !capture.stop {
            if index == 0 { baseline = capture.pcm }
            else if capture.pcm != baseline { return "FAIL different replay PCM" }
            do { try capture.pcm.write(to: directory.appending(path: "speech-\(index).f32")) }
            catch { return "FAIL \(error)" }
        }
    }
    return "PASS " + report
}

@main
struct Probe: App {
    @State private var message = "KernStride · Qwen3-TTS"
    var body: some Scene {
        WindowGroup {
            Text(message).padding().task {
                let result = await Task.detached { verify() }.value
                message = result
                print(result)
                fflush(nil)
                try? result.write(to: URL.documentsDirectory.appending(path: "result.txt"), atomically: true, encoding: .utf8)
                if CommandLine.arguments.contains("--batch") { exit(result.hasPrefix("PASS") ? 0 : 1) }
            }
        }
    }
}
