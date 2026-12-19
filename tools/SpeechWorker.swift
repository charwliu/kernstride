// Private newline-delimited IPC. No network recognition or asset installation.
import AVFoundation
import Speech
import Foundation

struct Failure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}


func emit(_ event: [String: Any]) throws {
    var payload = event
    if event["type"] as? String == "speech.completed" {
        var usage = rusage()
        if getrusage(RUSAGE_SELF, &usage) == 0 { payload["worker_peak_rss_bytes"] = usage.ru_maxrss }
    }
    var bytes = try JSONSerialization.data(withJSONObject: payload)
    bytes.append(10)
    try FileHandle.standardOutput.write(contentsOf: bytes)
}

struct Request: Decodable {
    let task: String
    let model: String?
    let reference: String?
    let transcript: String?
    let locale: String
    let language: String?
    let path: String?
    let text: String?
    let voice: String?
    let speed: Double?

    // The rounded value settles the range except at its exact boundaries.
    // There, compare significant digits without truncating a long decimal tail.
    private func checkSpeed(_ literal: Data) throws {
        guard let speed, (0.5...2).contains(speed) else { throw Failure("Invalid speech speed") }
        if model == nil && speed > 0.5 && speed < 2 { return }
        let digits = String(decoding: literal, as: UTF8.self)
            .prefix { $0 != "e" && $0 != "E" }.filter { $0.isNumber }.drop { $0 == "0" }
        let exact = digits.dropFirst().allSatisfy { $0 == "0" }
        if model != nil {
            guard speed == 1, digits.first == "1", exact else { throw Failure("Invalid clone speed") }
        } else if speed == 0.5 {
            guard digits.first == "5" else { throw Failure("Speech speed below 0.5") }
        } else {
            guard digits.first == "1" || (digits.first == "2" && exact) else { throw Failure("Speech speed above 2") }
        }
    }

    // IPC requests are flat. Track separators outside strings to preserve
    // the speed literal and detect keys coalesced by Foundation.
    static func read() throws -> Request {
        guard let request = try next() else { throw Failure("Missing request") }
        return request
    }

    static func next() throws -> Request? {
        var buffer: UnsafeMutablePointer<CChar>?
        var capacity = 0
        defer { free(buffer) }
        let count = getline(&buffer, &capacity, stdin)
        if count < 0, feof(stdin) != 0 { return nil }
        guard count > 0, let buffer else { throw Failure("Missing request") }
        let data = Data(bytes: buffer, count: count)
        var quoted = false, escaped = false, members = 0
        var keyStart = 0, colon = 0
        var speedLiteral: Data?
        for (index, byte) in data.enumerated() {
            if escaped { escaped = false; continue }
            if quoted && byte == UInt8(ascii: "\\") { escaped = true }
            else if byte == UInt8(ascii: "\"") { quoted.toggle() }
            else if !quoted && byte == UInt8(ascii: ":") {
                members += 1
                colon = index
            } else if !quoted && (byte == UInt8(ascii: "{") || byte == UInt8(ascii: ",") ||
                                   byte == UInt8(ascii: "}")) {
                if keyStart < colon && colon < index {
                    let key = try JSONDecoder().decode(String.self, from: data[keyStart..<colon])
                    if key == "speed" { speedLiteral = data[(colon + 1)..<index] }
                }
                keyStart = index + 1
            }
        }
        guard String(data: data, encoding: .utf8) != nil,
              let fields = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              fields.count == members, fields.values.allSatisfy({ $0 is String || $0 is NSNumber })
        else { throw Failure("Invalid request fields") }
        let q = try JSONDecoder().decode(Request.self, from: data)
        if q.speed != nil {
            guard let speedLiteral else { throw Failure("Missing speed literal") }
            try q.checkSpeed(speedLiteral)
        }
        guard q.locale.withCString({ ks_speech_locale($0, q.locale.utf8.count) }) else {
            throw Failure("Invalid locale")
        }
        func valid(_ value: String, limit: Int = 8192) -> Bool {
            value.utf8.count <= limit && !value.utf8.contains(0) &&
                value.unicodeScalars.contains { !$0.properties.isWhitespace }
        }
        if let path = q.path {
            guard q.task == "recognize", valid(path, limit: Int.max), q.model == nil, q.language == nil,
                  q.reference == nil, q.transcript == nil, q.text == nil, q.voice == nil, q.speed == nil
            else { throw Failure("Invalid recognition request") }
        } else {
            guard q.task == "synthesize", valid(q.text ?? "") else { throw Failure("Invalid synthesis request") }
            if let model = q.model {
                guard let language = q.locale.withCString({ ks_speech_language($0) }),
                      q.language.map({ $0 == String(cString: language) }) ?? true,
                      valid(model, limit: Int.max), valid(q.reference ?? "", limit: Int.max),
                      q.voice == "clone",
                      q.transcript.map({ valid($0) }) ?? true
                else { throw Failure("Invalid clone request") }
            } else {
                guard q.reference == nil, q.transcript == nil, q.language == nil,
                      q.voice.map({ $0.isEmpty || valid($0, limit: 256) }) ?? true
                else { throw Failure("Invalid system voice request") }
            }
        }
        return q
    }

    func matchesLocale(_ tag: String) -> Bool {
        let requested = locale.replacingOccurrences(of: "_", with: "-")
        return tag.replacingOccurrences(of: "_", with: "-").caseInsensitiveCompare(requested) == .orderedSame
    }
}

// The wire format and frame-count conversion both require exact integer Hz.
func speechSampleRate(_ format: AVAudioFormat) throws -> Int {
    guard let hz = Int(exactly: format.sampleRate), (8000...96000).contains(hz) else {
        throw Failure("Expected an integer sample rate of 8–96 kHz")
    }
    return hz
}

func audio(_ path: String) throws -> AVAudioFile {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let f = file.processingFormat
    let hz = try speechSampleRate(f)
    guard (1...2).contains(f.channelCount),
          file.length > 0, Double(file.length) <= Double(600 * hz) else {
        throw Failure("Expected up to 10 minutes, mono or stereo, 8–96 kHz")
    }
    return file
}

func recognize(_ file: AVAudioFile, _ locale: Locale, segments: Bool) async throws -> String {
    let module = SpeechTranscriber(locale: locale, transcriptionOptions: [],
                                   reportingOptions: [], attributeOptions: [.audioTimeRange])
    let analyzer = SpeechAnalyzer(modules: [module])
    async let processing: Void = startAnalysis(analyzer, file)
    let rate = file.processingFormat.sampleRate
    let duration = Double(file.length) / rate
    var transcript = ""
    for try await result in module.results where result.isFinal {
        let text = String(result.text.characters)
        let start = result.range.start.seconds
        let end = result.range.end.seconds
        guard start.isFinite, end.isFinite, start >= 0, end >= start else {
            throw Failure("Invalid speech time range")
        }
        transcript += text
        if segments {
            // Resampling can place the last endpoint a fraction of a source
            // frame past EOF. Normalize it before emitting integer microseconds.
            guard start <= duration, end <= duration + 1 / rate else {
                throw Failure("Speech time range exceeds input")
            }
            try emit(["type": "speech.segment", "text": text,
                      "start_us": Int64((start * 1e6).rounded()),
                      "end_us": Int64((min(end, duration) * 1e6).rounded())])
        }
    }
    try await processing
    return transcript
}

func startAnalysis(_ analyzer: SpeechAnalyzer, _ file: AVAudioFile) async throws {
    do {
        try await analyzer.start(inputAudioFile: file, finishAfterFile: true)
    } catch {
        await analyzer.cancelAndFinishNow()
        throw error
    }
}

// Some system voices end with a single sample and signal completion only
// through the delegate. Preserve that sample and settle exactly once.
// Convert each buffer independently, without accumulating the utterance.
final class Sink: NSObject, AVSpeechSynthesizerDelegate, @unchecked Sendable {
    private let lock = NSLock()
    var frames = 0
    var rate = 0
    var finish: CheckedContinuation<Void, Error>?
    func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        lock.lock()
        defer { lock.unlock() }
        guard let completion = finish else { return }
        finish = nil
        if frames > 0 { completion.resume() }
        else { completion.resume(throwing: Failure("Voice produced no audio")) }
    }
    func receive(_ buffer: AVAudioBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard let completion = finish else { return }
        do {
            guard let pcm = buffer as? AVAudioPCMBuffer else { throw Failure("Missing PCM") }
            if pcm.frameLength == 0 {
                guard frames > 0 else { throw Failure("Voice produced no audio") }
                finish = nil
                completion.resume()
                return
            }
            let hz = try speechSampleRate(pcm.format)
            guard pcm.format.channelCount == 1, rate == 0 || rate == hz else {
                throw Failure("Unexpected voice format")
            }
            rate = hz
            for offset in stride(from: 0, to: Int(pcm.frameLength), by: 4096) {
                let count = min(4096, Int(pcm.frameLength) - offset)
                var data = Data(capacity: count * 2)
                if let source = pcm.floatChannelData?[0] {
                    for i in offset..<(offset + count) {
                        guard source[i].isFinite else { throw Failure("Invalid sample") }
                        var v = Int16(clamping: Int((min(1, max(-1, source[i])) * 32768).rounded()))
                        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
                    }
                } else if let source = pcm.int16ChannelData?[0] {
                    data.append(Data(bytes: source + offset, count: count * 2))
                } else { throw Failure("Unsupported voice format") }
                try emit(["type": "speech.audio", "format": "pcm_s16le", "channels": 1,
                          "sample_rate": rate, "start_frame": frames, "frames": count,
                          "audio": data.base64EncodedString()])
                frames += count
            }
        } catch {
            finish = nil
            completion.resume(throwing: error)
        }
    }
}

@MainActor
func synthesize(_ q: Request, voice: AVSpeechSynthesisVoice) async throws {
    let synth = AVSpeechSynthesizer()
    let sentence = AVSpeechUtterance(string: q.text ?? "")
    sentence.voice = voice
    sentence.rate = AVSpeechUtteranceDefaultSpeechRate * Float(q.speed ?? 1)
    let sink = Sink()
    synth.delegate = sink
    try await withCheckedThrowingContinuation { continuation in
        sink.finish = continuation
        synth.write(sentence) { sink.receive($0) }
    }
    withExtendedLifetime(synth) {}
    try emit(["type": "speech.completed", "frames": sink.frames, "sample_rate": sink.rate,
              "channels": 1, "voice": voice.identifier])
}

func systemVoice(_ q: Request) throws -> AVSpeechSynthesisVoice {
    let voices = AVSpeechSynthesisVoice.speechVoices().filter { q.matchesLocale($0.language) }
    let name = q.voice ?? ""
    let chosen = name.isEmpty ? voices.first.flatMap { AVSpeechSynthesisVoice(language: $0.language) } :
        voices.first { $0.identifier == name || $0.name == name }
    guard let voice = chosen, q.matchesLocale(voice.language) else {
        throw Failure("No matching local voice for " + q.locale + " " + name)
    }
    return voice
}

@main struct SpeechWorker {
    static func main() async {
        var parameter: String?
        do {
            if CommandLine.arguments.dropFirst().elementsEqual(["--synthesis-stream"]) {
                while let q = try Request.next() {
                    guard q.task == "synthesize", q.model == nil else { throw Failure("Expected a system synthesis request") }
                    try await synthesize(q, voice: systemVoice(q))
                }
                return
            }
            let q: Request
            do { q = try Request.read() }
            catch {
                try emit(["type": "speech.error", "code": "invalid_speech_event"])
                exit(1)
            }
            if q.model != nil {
                parameter = "reference_audio"
                try await qwenSpeech(q)
                return
            }
            if let path = q.path {
                parameter = "file"
                let file = try audio(path)
                parameter = "language"
                guard let selected = await SpeechTranscriber.installedLocales.first(where: {
                    q.matchesLocale($0.identifier)
                }) else { throw Failure("No installed offline recognizer for " + q.locale) }
                parameter = nil
                try emit(["type": "ready", "sample_rate": speechSampleRate(file.processingFormat),
                          "channels": file.processingFormat.channelCount, "frames": file.length])
                if readLine() == "begin" {
                    let transcript = try await recognize(file, selected, segments: true)
                    try emit(["type": "speech.completed", "text": transcript])
                }
            } else {
                parameter = (q.voice ?? "").isEmpty ? "language" : "voice"
                let voice = try systemVoice(q)
                parameter = nil
                try emit(["type": "ready", "voice": voice.identifier])
                if readLine() == "begin" { try await synthesize(q, voice: voice) }
            }
        } catch {
            var event = ["type": "speech.error", "message": String(describing: error)]
            event["param"] = parameter
            try? emit(event)
            exit(1)
        }
    }
}
