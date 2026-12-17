import Foundation
import AVFoundation
import Speech

// Cloning selects a language, unlike an explicit system voice or ASR request.
// Prefer an exact tag, then the same likely script and region. Resolve ties
// deterministically instead of relying on the order of installed assets.
private func referenceLocale(_ q: Request, _ installed: [Locale]) -> Locale? {
    let requested = Locale(identifier: q.locale).language
    guard let code = requested.languageCode else { return nil }
    func rank(_ candidate: Locale) -> Int {
        if q.matchesLocale(candidate.identifier) { return 0 }
        let language = candidate.language
        if language.maximalIdentifier == requested.maximalIdentifier { return 1 }
        if language.script == requested.script { return 2 }
        return 3
    }
    return installed.filter { $0.language.languageCode == code }.min {
        (rank($0), $0.identifier) < (rank($1), $1.identifier)
    }
}

func qwenSpeech(_ q: Request) async throws {
    guard let path = q.reference else { throw Failure("Missing reference audio") }
    var format: [String:Any] = ["type":"ready", "voice":q.voice ?? ""]
    let file = try audio(path)
    let hz = try speechSampleRate(file.processingFormat)
    let duration = Double(file.length) / Double(hz)
    guard (1...30).contains(duration) else { throw Failure("Expected 1 to 30 seconds of reference speech") }
    format["sample_rate"] = hz
    format["channels"] = file.processingFormat.channelCount
    format["frames"] = file.length
    try emit(format)
    guard readLine() == "begin" else { return }
    var referenceText = q.transcript
    let signal = try referencePCM(path)
    guard (24000...720000).contains(signal.count), signal.allSatisfy(\.isFinite),
          signal.contains(where: { abs($0) > 0.0001 }) else { throw Failure("Empty or invalid voice reference") }
    try signal.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path + ".pcm"), options: .withoutOverwriting) }
    if referenceText == nil, let locale = referenceLocale(q, await SpeechTranscriber.installedLocales) {
        let decoded = try await recognize(audio(path), locale, segments: false)
        let text = decoded.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= 8192 else {
            throw Failure("Reference speech was not recognized. Supply its exact transcript.")
        }
        referenceText = text
    }
    let mode = referenceText == nil ? "x-vector" : (q.transcript == nil ? "icl-auto" : "icl")
    try emit(["type":"speech.prepared", "mode":mode, "transcript":referenceText ?? ""])
}

private func referencePCM(_ path: String) throws -> [Float] {
    let file = try audio(path)
    guard let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1),
          let converter = AVAudioConverter(from: file.processingFormat, to: format),
          let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 8192),
          let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8192)
    else { throw Failure("Invalid reference format") }
    var signal = [Float]()
    while signal.count <= 720000 {
        var failure: NSError?
        var readFailed = false
        let result = converter.convert(to: output, error: &failure) { count, status in
            if file.framePosition >= file.length { status.pointee = .endOfStream; return nil }
            do { try file.read(into: input, frameCount: min(count, input.frameCapacity)) }
            catch { readFailed = true }
            if readFailed || input.frameLength == 0 { status.pointee = .endOfStream; return nil }
            status.pointee = .haveData
            return input
        }
        guard !readFailed, failure == nil, result != .error, let data = output.floatChannelData,
              result == .endOfStream || output.frameLength > 0 else { throw Failure("Invalid reference PCM (\(result.rawValue), read \(readFailed), \(failure?.localizedDescription ?? "no data"))") }
        signal.append(contentsOf: UnsafeBufferPointer(start: data[0], count: Int(output.frameLength)))
        if result == .endOfStream { break }
    }
    return signal
}
