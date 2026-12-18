import Foundation

enum SpeechCheckError: Error { case invalidRecord }
typealias SpeechRecord = [String: Any]

func speechRequire(_ valid: Bool) throws {
    guard valid else { throw SpeechCheckError.invalidRecord }
}

func speechInt(_ obj: SpeechRecord, _ key: String) throws -> Int {
    guard let n = obj[key] as? NSNumber, ["i", "q", "Q"].contains(String(cString: n.objCType)),
          let value = n as? Int, value >= 0 else { throw SpeechCheckError.invalidRecord }
    return value
}

func speechRecord(_ data: Data) throws -> SpeechRecord {
    guard let obj = try JSONSerialization.jsonObject(with: data) as? SpeechRecord else {
        throw SpeechCheckError.invalidRecord
    }
    return obj
}

struct TranscriptCheck {
    let duration: Int
    var text = ""
    var lastStart = 0
    var done = false

    mutating func accept(_ item: SpeechRecord) throws {
        guard !done, let part = item["text"] as? String else { throw SpeechCheckError.invalidRecord }
        if item["type"] as? String == "speech.completed" {
            try speechRequire(text == part)
            done = true
            return
        }
        let start = try speechInt(item, "start_us"), end = try speechInt(item, "end_us")
        try speechRequire(item["type"] as? String == "speech.segment" &&
                          lastStart <= start && start <= end && end <= duration)
        lastStart = start
        text += part
    }
}

struct SynthesisCheck {
    var mode: String? = nil
    var voice: String? = nil
    var output: URL? = nil
    var generation: Int? = nil
    var samples = Data()
    var rate = 0
    var done = false

    mutating func accept(_ item: SpeechRecord) throws {
        let hz = try speechInt(item, "sample_rate"), frames = try speechInt(item, "frames")
        try speechRequire(try speechInt(item, "channels") == 1)
        try speechRequire(!done && (8000...96000).contains(hz) && (rate == 0 || hz == rate) &&
                          frames > 0 && frames <= 500_000_000)
        rate = hz
        if item["type"] as? String == "speech.audio" {
            let start = try speechInt(item, "start_frame")
            guard output == nil, start == samples.count / 2, frames <= 4096,
                  item["format"] as? String == "pcm_s16le", let encoded = item["audio"] as? String,
                  let data = Data(base64Encoded: encoded), data.count == frames * 2,
                  data.base64EncodedString() == encoded else { throw SpeechCheckError.invalidRecord }
            samples.append(data)
            return
        }
        guard item["type"] as? String == "speech.completed", let name = item["voice"] as? String,
              !name.isEmpty, voice == nil || name == voice else { throw SpeechCheckError.invalidRecord }
        if let mode {
            try speechRequire(item["model"] as? String == "Qwen3-TTS" && item["mode"] as? String == mode &&
                              hz == 24000 && frames % 1920 == 0 && (2..<8192).contains(frames / 1920))
            let n = try speechInt(item, "worker_generation")
            let bytes = try speechInt(item, "device_bytes"), peak = try speechInt(item, "device_peak_bytes")
            try speechRequire(n > 0 && (generation == nil || n == generation) && bytes > 0 && peak >= bytes)
        }
        if let output {
            try speechRequire(item["wav"] as? String == output.path)
            let file = try Data(contentsOf: output)
            try speechRequire(file.count == 44 + frames * 2)
            func field(_ offset: Int, _ bytes: Int) -> Int {
                file[offset..<(offset + bytes)].reversed().reduce(0) { $0 * 256 + Int($1) }
            }
            try speechRequire(file.prefix(4) == Data("RIFF".utf8) && field(4, 4) == file.count - 8 &&
                              file[8..<16] == Data("WAVEfmt ".utf8) && field(16, 4) == 16 &&
                              field(20, 2) == 1 && field(22, 2) == 1 && field(24, 4) == hz &&
                              field(28, 4) == 2 * hz && field(32, 2) == 2 && field(34, 2) == 16 &&
                              file[36..<40] == Data("data".utf8) && field(40, 4) == frames * 2)
            samples = file.dropFirst(44)
        } else {
            try speechRequire(item["wav"] == nil && samples.count == frames * 2)
        }
        done = true
    }
}

func checkSpeechMutations() throws {
    var check = SynthesisCheck()
    let chunk: SpeechRecord = ["type":"speech.audio", "sample_rate":24000, "channels":1,
                               "frames":1, "start_frame":0, "format":"pcm_s16le", "audio":"AAA="]
    for (key, value) in [("audio", "AAAA" as Any), ("type", "unknown"), ("channels", true),
                         ("frames", 1.0), ("start_frame", 1), ("format", "wav")] {
        var bad = chunk
        bad[key] = value
        precondition((try? check.accept(bad)) == nil)
    }
    try check.accept(chunk)
    let end: SpeechRecord = ["type":"speech.completed", "sample_rate":24000, "channels":1,
                             "frames":1, "voice":"test"]
    try check.accept(end)
    precondition((try? check.accept(end)) == nil)
    var asr = TranscriptCheck(duration: 100)
    let segment: SpeechRecord = ["type":"speech.segment", "text":"a", "start_us":1, "end_us":100]
    try asr.accept(segment)
    try asr.accept(["type":"speech.completed", "text":"a"])
    precondition((try? asr.accept(segment)) == nil)
}
