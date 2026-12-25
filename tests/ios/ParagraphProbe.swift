import Foundation
import KernStrideTTS
import Metal
import SwiftUI
import UIKit
import os

private final class MemoryPeak: @unchecked Sendable {
    private let device: any MTLDevice
    private let lock = NSLock()
    private let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "KernStride.MemoryProbe"))
    private var metal: UInt64 = 0
    private var physical: UInt64 = 0
    private var available = UInt64.max

    init?(interval: DispatchTimeInterval = .milliseconds(10)) {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        self.device = device
        sample()
        timer.schedule(deadline: .now(), repeating: interval, leeway: .milliseconds(1))
        timer.setEventHandler { [weak self] in self?.sample() }
        timer.activate()
    }

    deinit { timer.cancel() }

    private func sample() {
        let metal = UInt64(device.currentAllocatedSize)
        let available = UInt64(os_proc_available_memory())
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        lock.withLock {
            self.metal = max(self.metal, metal)
            if result == KERN_SUCCESS { self.physical = max(self.physical, info.phys_footprint) }
            self.available = min(self.available, available)
        }
    }

    func snapshot() -> [String: UInt64] {
        sample()
        return lock.withLock { ["metal_peak_bytes": metal, "physical_peak_bytes": physical, "min_available_bytes": available] }
    }
}

private final class Capture {
    let paragraph: UInt32
    let started = ProcessInfo.processInfo.systemUptime
    var firstAudio: Double?
    var streamLag = 0.0
    var pcm = Data()

    init(_ paragraph: UInt32) { self.paragraph = paragraph }
}

private func synthesize(_ session: OpaquePointer, text: String, paragraph: UInt32, error: inout [CChar]) -> (Int32, Capture) {
    let capture = Capture(paragraph)
    let result = withExtendedLifetime(capture) {
        ks_tts_speak_paragraph(session, text, "chinese", "vivian", paragraph, { context, id, frame, data, count in
            guard let context, let data, count > 0 else { return 1 }
            let capture = Unmanaged<Capture>.fromOpaque(context).takeUnretainedValue()
            let elapsed = ProcessInfo.processInfo.systemUptime - capture.started
            guard elapsed < 120, id == capture.paragraph, frame == UInt64(capture.pcm.count / MemoryLayout<Float>.size),
                  UnsafeBufferPointer(start: data, count: count).allSatisfy(\.isFinite) else { return 1 }
            let first = capture.firstAudio ?? elapsed
            capture.firstAudio = first
            capture.streamLag = max(capture.streamLag, elapsed - first - Double(frame) / 24000)
            capture.pcm.append(Data(bytes: data, count: count * MemoryLayout<Float>.size))
            return 0
        }, Unmanaged.passUnretained(capture).toOpaque(), &error, error.count)
    }
    return (result, capture)
}

private func verifyRollover(_ session: OpaquePointer, corpus: URL, directory: URL, memory: MemoryPeak,
                            error: inout [CChar]) throws -> String {
    let paragraphs = try String(contentsOf: corpus, encoding: .utf8).split(whereSeparator: \.isNewline)
    let progress = directory.appending(path: "progress.jsonl")
    try Data().write(to: progress)
    let log = try FileHandle(forWritingTo: progress)
    defer { try? log.close() }
    var previous: UInt32 = 0
    var rollovers: [UInt32] = []
    for (index, source) in paragraphs.enumerated() {
        let paragraph = UInt32(index + 1)
        print("START paragraph \(paragraph), \(previous) cached positions")
        let (result, capture) = synthesize(session, text: String(source), paragraph: paragraph, error: &error)
        guard result == 0, let first = capture.firstAudio, !capture.pcm.isEmpty else {
            return "FAIL paragraph \(paragraph): \(result) \(errorText(error))"
        }
        let state = ks_tts_get_context_info(session)
        var metrics: [String: Any] = [
            "paragraph": paragraph, "previous_position": previous, "position": state.positions, "resets": state.resets,
            "budget": state.budget, "first_audio": first, "elapsed": ProcessInfo.processInfo.systemUptime - capture.started,
            "audio_seconds": Double(capture.pcm.count) / 96000, "stream_lag": capture.streamLag,
        ]
        for (name, value) in memory.snapshot() { metrics[name] = value }
        var line = try JSONSerialization.data(withJSONObject: metrics, options: .sortedKeys)
        line.append(10)
        print(String(decoding: line, as: UTF8.self), terminator: "")
        try log.write(contentsOf: line)
        try capture.pcm.write(to: directory.appending(path: "paragraph-\(paragraph).f32"))
        if paragraph == 1 {
            guard state.resets == 1, state.positions > 0 else { return "FAIL first paragraph context" }
        } else if rollovers.count == 3 {
            guard state.resets == 0, state.positions > previous else { return "FAIL did not resume context reuse" }
            return "PASS accumulated to \(rollovers) positions across three rollovers and continued reading"
        } else if state.resets != 0 {
            guard state.resets == 1, state.positions > 0, state.positions < previous, previous >= state.budget / 2 else {
                return "FAIL unexpected rollover state at paragraph \(paragraph)"
            }
            rollovers.append(previous)
        } else {
            guard state.positions > previous else { return "FAIL context did not grow at paragraph \(paragraph)" }
        }
        previous = state.positions
    }
    return "FAIL corpus ended before rollover and the subsequent paragraph"
}

private func errorText(_ error: [CChar]) -> String {
    String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
}

private func verify() throws -> String {
    let directory = URL.documentsDirectory
    let longRun = CommandLine.arguments.contains("--rollover")
    let recordings = directory.appending(path: longRun ? "paragraph-rollover" : "paragraph-continuation")
    try FileManager.default.createDirectory(at: recordings, withIntermediateDirectories: true)
    var error = [CChar](repeating: 0, count: 1024)
    let memory = longRun ? MemoryPeak() : nil
    guard let session = ks_tts_open(directory.appending(path: "model").path, KS_TTS_INT8, &error, error.count) else {
        return "FAIL open: \(errorText(error))"
    }
    defer { ks_tts_close(session) }
    if longRun {
        guard let memory else { return "FAIL missing Metal memory sampler" }
        guard let corpus = Bundle.main.url(forResource: "speech_paragraphs_zh", withExtension: "txt") else {
            return "FAIL missing rollover corpus"
        }
        return try verifyRollover(session, corpus: corpus, directory: recordings, memory: memory, error: &error)
    }

    let sample = [
        "第一天早晨，邮差骑着蓝色自行车经过广场。猫咪在窗边等他。",
        "第二天傍晚，图书管理员把三本新书放回架子。窗外开始下雨。",
        "第三天中午，兄妹在河边找到一把红色雨伞。他们把雨伞交给了车站。",
    ]
    var first = Data()
    var second = Data()
    var rollover = Data()
    var lines: [String] = []
    let wide = sample[1] + String(repeating: " ", count: 2300) + sample[2]
    let requests = [(1, sample[0]), (2, sample[1]), (3, sample[2]), (1, sample[0]), (1, sample[1]), (2, wide), (1, wide)]
    for (index, request) in requests.enumerated() {
        let (result, capture) = synthesize(session, text: request.1, paragraph: UInt32(request.0), error: &error)
        guard result == 0, let firstAudio = capture.firstAudio, !capture.pcm.isEmpty else {
            return "FAIL paragraph \(index): \(result) \(errorText(error))"
        }
        if index == 0 { first = capture.pcm }
        if index == 1 { second = capture.pcm }
        if index == 3, capture.pcm != first { return "FAIL repeat after reset differed" }
        if index == 4, capture.pcm == second { return "FAIL the second paragraph did not reflect the context" }
        if index == 5 { rollover = capture.pcm }
        if index == 6, capture.pcm != rollover { return "FAIL automatic and fresh context produced different PCM" }
        let elapsed = ProcessInfo.processInfo.systemUptime - capture.started
        lines.append("\(index) first=\(firstAudio) audio=\(Double(capture.pcm.count) / 96000) elapsed=\(elapsed)")
        try capture.pcm.write(to: recordings.appending(path: "paragraph-\(index).f32"))
    }
    return "PASS paragraph IDs, frame offsets, context reuse, restart, and automatic context reset\n" + lines.joined(separator: "\n")
}

@main
struct ParagraphProbe: App {
    @State private var message = "KernStride paragraph continuation"

    var body: some Scene {
        WindowGroup {
            Text(message).padding().task {
                UIApplication.shared.isIdleTimerDisabled = true
                defer { UIApplication.shared.isIdleTimerDisabled = false }
                let result = await Task.detached {
                    do { return try verify() }
                    catch { return "FAIL \(error)" }
                }.value
                message = result
                print(result)
                let name = CommandLine.arguments.contains("--rollover") ? "paragraph-rollover.txt" : "paragraph-continuation.txt"
                try? result.write(to: URL.documentsDirectory.appending(path: name),
                                  atomically: true, encoding: .utf8)
                if CommandLine.arguments.contains("--batch") { exit(result.hasPrefix("PASS") ? 0 : 1) }
            }
        }
    }
}
