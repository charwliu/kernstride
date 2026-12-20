import Foundation

import KernStrideInference

public enum KVFormat: String, Sendable { case bf16, int8 }
public enum ToolProbe: Int32, Sendable { case automatic, parallel, required, named }

public enum ChatValue: Sendable {
    case null, bool(Bool), integer(Int64), unsigned(UInt64), number(Double), string(String)
    case array([ChatValue]), object([String: ChatValue])

    var value: Any {
        switch self {
        case .null: return NSNull()
        case .bool(let v): return v
        case .integer(let v): return v
        case .unsigned(let v): return v
        case .number(let v): return v
        case .string(let v): return v
        case .array(let v): return v.map(\.value)
        case .object(let v): return v.mapValues(\.value)
        }
    }

    static func fromJSON(_ value: Any) throws -> ChatValue {
        switch value {
        case is NSNull: return .null
        case let v as String: return .string(v)
        case let v as NSNumber:
            switch String(cString: v.objCType) {
            case "c": return .bool(v.boolValue)
            case "Q": return .unsigned(v.uint64Value)
            case "f", "d": return .number(v.doubleValue)
            default: return .integer(v.int64Value)
            }
        case let v as [Any]: return .array(try v.map(fromJSON))
        case let v as [String: Any]: return .object(try v.mapValues(fromJSON))
        default: throw InferenceError("Invalid JSON field")
        }
    }
}

public enum ChatRole: String, Sendable { case system, developer, user, assistant }
public enum ImageDetail: String, Sendable { case auto, low, high, original }
public enum TemporalMode: String, Sendable { case auto, paired }
public enum ContentPart: Sendable {
    case text(String)
    case image(dataURL: String, detail: ImageDetail = .auto)
    case video(dataURL: String, intervalUs: Range<Int64>? = nil, temporal: TemporalMode = .auto)

    var object: [String: Any] {
        switch self {
        case .text(let text): return ["type":"input_text", "text":text]
        case .image(let url, let detail): return ["type":"input_image", "image_url":url, "detail":detail.rawValue]
        case .video(let url, let range, let temporal):
            var part: [String: Any] = ["type":"input_video", "video_data":url, "temporal_mode":temporal.rawValue]
            if let range { part["start_us"] = range.lowerBound; part["end_us"] = range.upperBound }
            return part
        }
    }
}

public enum ChatItem: Sendable {
    case message(ChatRole, [ContentPart])
    case call(id: String, name: String, arguments: [String:ChatValue])
    case callJSON(id: String, name: String, arguments: String)
    case result(id: String, output: String)

    func object() throws -> [String: Any] {
        switch self {
        case .message(let role, let content): return ["role":role.rawValue, "content":content.map(\.object)]
        case .call(let id, let name, let arguments):
            let data = try JSONSerialization.data(withJSONObject:arguments.mapValues(\.value), options:.sortedKeys)
            return ["type":"function_call", "name":name, "call_id":id, "arguments":String(decoding:data, as:UTF8.self)]
        case .callJSON(let id, let name, let arguments):
            return ["type":"function_call", "name":name, "call_id":id, "arguments":arguments]
        case .result(let id, let output): return ["type":"function_call_output", "call_id":id, "output":output]
        }
    }
}

public struct FunctionTool: Sendable {
    enum FoundationSchemaSource: Sendable {
        case sdk(String), original(String, projection: String?)
    }
    public let name: String, description: String, parameters: [String:ChatValue], strict: Bool?
    let foundationSchema: FoundationSchemaSource?
    public init(name: String, description: String, parameters: [String:ChatValue], strict: Bool? = nil) {
        self.name = name
        self.description = description
        self.parameters = parameters
        self.strict = strict
        self.foundationSchema = nil
    }

    init(name: String, description: String, foundationSchema: String, original: Bool = false,
         projection: String? = nil) {
        self.name = name
        self.description = description
        self.parameters = [:]
        self.strict = false
        self.foundationSchema = original ? .original(foundationSchema, projection:projection) : .sdk(foundationSchema)
    }
}

public enum ToolChoice: Sendable { case auto, none, required, named(String) }
public struct ChatRequest: Sendable {
    public var input: [ChatItem]
    public var tools: [FunctionTool] = []
    public var temperature: Double = 0, topP: Double = 1
    public var maxOutputTokens: Int?
    public var reasoning = false, parallelTools = false
    public var toolChoice: ToolChoice = .auto
    var foundationUsesLedger = false
    public init(input: [ChatItem]) { self.input = input }

    public func encode() throws -> Data {
        var body: [String:Any] = ["input":try input.map { try $0.object() }, "temperature":temperature,
                                 "top_p":topP, "parallel_tool_calls":parallelTools]
        if let maxOutputTokens { body["max_output_tokens"] = maxOutputTokens }
        if reasoning { body["reasoning"] = ["effort":"medium"] }
        body["tools"] = tools.map { tool -> [String:Any] in
            var f: [String:Any] = ["type":"function","name":tool.name,"description":tool.description]
            switch tool.foundationSchema {
            case .sdk(let schema): f["parameters"] = schema
            case .original(let schema, let projection):
                f["inline_parameters"] = schema
                if let projection { f["parameters"] = projection }
            case nil:
                if !tool.parameters.isEmpty { f["parameters"] = tool.parameters.mapValues(\.value) }
            }
            if let strict = tool.strict { f["strict"] = strict }
            return f
        }
        switch toolChoice {
        case .auto: body["tool_choice"] = "auto"
        case .none: body["tool_choice"] = "none"
        case .required: body["tool_choice"] = "required"
        case .named(let name): body["tool_choice"] = ["type":"function","name":name]
        }
        let data = try JSONSerialization.data(withJSONObject:body, options:.sortedKeys)
        guard tools.contains(where: { $0.foundationSchema != nil }) else {
            guard data.count <= ks_request_body_limit() else { throw InferenceError("body",code:413) }
            return data
        }
        let wire = String(decoding:data,as:UTF8.self)
        let hostField = foundationUsesLedger ? KernstrideToolLedger.field : nil
        guard let converted = ks_foundation_request_json(wire, hostField) else {
            throw InferenceError.current()
        }
        return Data(String(cString:converted).utf8)
    }
}

public struct InferenceError: Error, Sendable, CustomStringConvertible {
    public let code: Int
    public let description: String
    init(_ text: String, code: Int = 400) {
        self.code = code
        self.description = text
    }
    static func current() -> Self {
        Self(String(cString: ks_error_message()), code: Int(ks_error_code()))
    }
}

// Each stream owns its prepared input, permit and generation until termination.
// The sole reader runs off the main actor. Cancellation may race only with next.
public final class KernstrideRuntime: @unchecked Sendable {
    private let handle: OpaquePointer
    public let descriptor: Data
    public var contextLimit: Int { Int(ks_context_limit(handle)) }
    public func probeTools(_ probe: ToolProbe = .automatic) -> Bool {
        ks_model_probe_tools(handle, probe.rawValue) == 1
    }

    private static func localFile(_ url: URL) -> Bool {
        let host = url.host?.lowercased() ?? ""
        return url.isFileURL && (host.isEmpty || host == "localhost") &&
            !url.path.isEmpty && !url.path.utf8.contains(0)
    }

    public init(speechExecutable: URL) throws {
        guard Self.localFile(speechExecutable) else {
            throw InferenceError("Expected a local executable")
        }
        guard let m = ks_speech_open(speechExecutable.path) else { throw InferenceError.current() }
        handle = m
        descriptor = Data(String(cString: ks_model_descriptor(m)).utf8)
    }

    public convenience init(executable: URL, checkpoint: URL, context: UInt32 = 0, mode: String = "native", kv: KVFormat = .bf16) throws {
        guard Self.localFile(checkpoint) else { throw InferenceError("Expected a local checkpoint") }
        try self.init(executable: executable, checkpoint: checkpoint.path, context: context, mode: mode, kv: kv)
    }

    // Keep Hub IDs relative until the native resolver checks the local cache.
    public init(executable: URL, checkpoint: String, context: UInt32 = 0, mode: String = "native", kv: KVFormat = .bf16) throws {
        guard Self.localFile(executable) else { throw InferenceError("Expected a local executable") }
        guard !checkpoint.utf8.contains(0), !mode.utf8.contains(0) else {
            throw InferenceError("Embedded NUL in model configuration")
        }
        guard let m = ks_model_open(executable.path, checkpoint, context, mode, kv.rawValue) else {
            throw InferenceError.current()
        }
        handle = m
        descriptor = Data(String(cString: ks_model_descriptor(m)).utf8)
    }
    deinit { ks_model_close(handle) }

    private func prepareHandle(_ input: InferenceRequest) throws -> OpaquePointer {
        let request: Data
        switch input {
        case .generate(let image): return try image.prepare(handle, edit: false)
        case .edit(let image): return try image.prepare(handle, edit: true)
        case .recognize(let audio, let locale):
            guard Self.localFile(audio), !locale.utf8.contains(0) else {
                throw InferenceError("Invalid speech input")
            }
            guard let p = ks_prepare_speech(handle, KS_SPEECH_RECOGNIZE, audio.path, locale, nil, 1, nil)
            else { throw InferenceError.current() }
            return p
        case .synthesize(let text, let locale, let voice, let speed, let output):
            guard output.map(Self.localFile) != false,
                  ![text, locale, voice].contains(where: { $0.utf8.contains(0) }) else {
                throw InferenceError("Invalid speech synthesis request")
            }
            guard let p = ks_prepare_speech(handle, KS_SPEECH_SYNTHESIZE, text, locale, voice, speed, output?.path)
            else { throw InferenceError.current() }
            return p
        case .cloneVoice(let text, let reference, let transcript, let locale, let output):
            guard Self.localFile(reference), output.map(Self.localFile) != false,
                  ![text, locale, transcript].contains(where: { $0.utf8.contains(0) })
            else { throw InferenceError("Invalid voice cloning request") }
            guard let p = ks_prepare_voice_clone(handle, text, locale, reference.path, transcript, output?.path)
            else { throw InferenceError.current() }
            return p
        case .chat(let chat): request = try chat.encode()
        }
        guard !request.contains(0), let json = String(data: request, encoding: .utf8) else {
            throw InferenceError("Invalid request encoding")
        }
        guard let p = ks_prepare(handle, KS_CHAT, json, nil) else { throw InferenceError.current() }
        return p
    }
    /// Read the budget repeatedly, then start one stream with the same encoded input.
    public final class PreparedRequest: @unchecked Sendable {
        fileprivate let owner: KernstrideRuntime
        fileprivate let value: OpaquePointer
        public let resources: KSResources
        public let chatResources: KSChatResources
        public let mediaResources: [KSMediaResources]
        public struct MediaFormat: Sendable {
            public let channels: UInt32
            public let colorFormat: String
            public let intervalUs: Range<Int64>?
            public let timestampsUs: [Int64]
        }
        public let mediaFormats: [MediaFormat]
        public let audioFormat: KSAudioFormat
        public var countInputTokens: Int { Int(resources.input_tokens) }
        private let lock = NSLock()
        private var claimed = false

        fileprivate init(_ owner: KernstrideRuntime, _ value: OpaquePointer) {
            self.owner = owner
            self.value = value
            resources = ks_resources(value)
            let chat = ks_chat_resources(value)
            chatResources = chat
            mediaResources = (0..<chat.media_count).map { ks_media_resources(value, $0) }
            mediaFormats = (0..<chat.media_count).map { i in
                let format = ks_media_format(value, i)
                let media = ks_media_resources(value, i)
                let frames = media.video == 0 ? 0 : media.sampled_frames
                return MediaFormat(channels: format.channels,
                    colorFormat: format.color_format.map { String(cString: $0) } ?? "",
                    intervalUs: media.video == 0 ? nil : format.start_us..<format.end_us,
                    timestampsUs: (0..<frames).map { ks_media_timestamp_us(value, i, $0) })
            }
            audioFormat = ks_audio_format(value)
        }
        deinit { ks_prepared_close(value) }

        fileprivate func claim() throws {
            try lock.withLock {
                guard !claimed else { throw InferenceError("Prepared request already consumed") }
                claimed = true
            }
        }
        public func events(session: String? = nil) -> AsyncThrowingStream<Data, Error> {
            owner.stream(session: session) { self }
        }
    }
    public func prepare(_ request: InferenceRequest) throws -> PreparedRequest {
        PreparedRequest(self, try prepareHandle(request))
    }
    public func resources(_ request: InferenceRequest) throws -> KSResources {
        try prepare(request).resources
    }
    public func audioFormat(_ request: InferenceRequest) throws -> KSAudioFormat {
        try prepare(request).audioFormat
    }
    public func countInputTokens(_ request: InferenceRequest) throws -> Int {
        Int(try resources(request).input_tokens)
    }
    public func contextLimit(session: String) throws -> Int {
        guard !session.utf8.contains(0) else { throw InferenceError("Invalid session") }
        let limit = ks_session_context_limit(handle, session)
        guard limit != 0 else { throw InferenceError.current() }
        return Int(limit)
    }
    public func reset(session: String) throws {
        guard !session.utf8.contains(0) else { throw InferenceError("Invalid session") }
        guard ks_reset(handle, session) != 0 else { throw InferenceError.current() }
    }
    private final class Reader: @unchecked Sendable {
        let value: OpaquePointer
        init(_ value: OpaquePointer) { self.value = value }
        deinit { ks_generation_close(value) }
    }
    // Pull one event at a time. Dropping the stream releases the generation,
    // including an image worker paused at its last progress event.
    private actor Cursor {
        var reader: Reader?
        var done = false
        let owner: KernstrideRuntime
        var prepare: (@Sendable () throws -> PreparedRequest)?
        let session: String?
        init(_ owner: KernstrideRuntime, _ prepare: @escaping @Sendable () throws -> PreparedRequest, _ session: String?) {
            self.owner = owner
            self.prepare = prepare
            self.session = session
        }
        func next() async throws -> Data? {
            if done { return nil }
            do {
                try Task.checkCancellation()
                if reader == nil {
                    if session?.utf8.contains(0) == true { throw InferenceError("Invalid session") }
                    guard let prepare else { throw InferenceError("Concurrent stream read") }
                    self.prepare = nil
                    let pending = try prepare()
                    try pending.claim()
                    reader = try await withTaskCancellationHandler {
                        guard let ticket = ks_admit(pending.value, session) else { throw InferenceError.current() }
                        defer { ks_permit_close(ticket) }
                        try Task.checkCancellation()
                        guard let generation = ks_begin(pending.value, ticket) else { throw InferenceError.current() }
                        return Reader(generation)
                    } onCancel: { ks_cancel_prepared(pending.value) }
                }
                guard let active = reader else { return nil }
                let data = try await withTaskCancellationHandler {
                    guard let raw = ks_next(active.value) else { throw InferenceError.current() }
                    return Data(String(cString: raw).utf8)
                } onCancel: { ks_cancel(active.value) }
                guard let object = try JSONSerialization.jsonObject(with: data) as? [String:Any],
                      let type = object["type"] as? String else { throw InferenceError("Malformed event") }
                if ["response.completed", "response.incomplete", "image.completed", "speech.completed"].contains(type) {
                    done = true
                    reader = nil
                } else {
                    try Task.checkCancellation()
                }
                return data
            } catch {
                done = true
                reader = nil
                throw error
            }
        }
    }
    public func events(_ request: InferenceRequest, session: String? = nil) -> AsyncThrowingStream<Data, Error> {
        stream(session: session) { try self.prepare(request) }
    }
    private func stream(session: String?, prepare: @escaping @Sendable () throws -> PreparedRequest)
        -> AsyncThrowingStream<Data, Error> {
        let cursor = Cursor(self, prepare, session)
        return AsyncThrowingStream(unfolding: { try await cursor.next() })
    }
}
