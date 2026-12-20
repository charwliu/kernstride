import Foundation
import FoundationModels
import ImageIO
import UniformTypeIdentifiers
import KernStrideInference

@available(macOS 27.2, *)
public struct KernstrideLanguageModel: LanguageModel {
    public typealias Executor = KernstrideExecutor
    public let executorConfiguration: UUID
    public let capabilities: LanguageModelCapabilities
    public let parallelTools: Bool
    public let requiredTools: Bool
    public let namedTools: Bool
    public let runtime: KernstrideRuntime
    public let ledger: KernstrideToolLedger?
    fileprivate let inlineToolSchemas: [String: Data]
    fileprivate var ledgerToolNames: Set<String>?
    /// Build an SDK-compatible projection with unique definition names.
    /// When a constraint cannot be represented by the SDK, pass the same
    /// original bytes in inlineToolSchemas for native validation.
    public static func foundationToolSchema(fromInlineJSON data: Data) throws -> GenerationSchema {
        guard let json = String(data:data, encoding:.utf8), !json.utf8.contains(0) else {
            throw InferenceError("Invalid inline tool schema")
        }
        guard let titled = ks_foundation_unique_titles_json(json) else { throw InferenceError.current() }
        return try JSONDecoder().decode(GenerationSchema.self,from:Data(String(cString:titled).utf8))
    }

    /// Supply original inline JSON schemas for enabled tools whose Foundation
    /// representation would otherwise lose constraints through shared names.
    public init(runtime: KernstrideRuntime, session: UUID = UUID(), ledger: KernstrideToolLedger? = nil,
                inlineToolSchemas: [String: Data] = [:]) throws {
        guard ledger == nil || ledger?.session == session else { throw InferenceError("Tool session mismatch") }
        self.ledger = ledger
        self.inlineToolSchemas = inlineToolSchemas
        self.runtime = runtime
        self.executorConfiguration = session
        guard let info = try JSONSerialization.jsonObject(with: runtime.descriptor) as? [String: Any],
              (info["tasks"] as? [String])?.contains("chat") == true,
              (info["inputs"] as? [String])?.contains("text") == true,
              (info["outputs"] as? [String])?.contains("text") == true,
              runtime.contextLimit > 0, info["context"] as? Int == runtime.contextLimit else {
            throw InferenceError("Expected a text chat model with a valid context")
        }
        let tools = info["tool_probe"] as? Bool == true && runtime.probeTools()
        parallelTools = tools && runtime.probeTools(.parallel)
        requiredTools = tools && runtime.probeTools(.required)
        namedTools = tools && runtime.probeTools(.named)
        if info["visual"] as? Bool == true {
            self.capabilities = .init(tools ? [.vision, .toolCalling] : [.vision])
        } else {
            self.capabilities = .init(tools ? [.toolCalling] : [])
        }
    }

    /// Registers the actual tool objects before enabling ledger-backed calls.
    public func makeSession(tools: [any Tool] = [], instructions: Instructions? = nil) throws -> LanguageModelSession {
        try LanguageModelSession(model:binding(tools),tools:tools,instructions:instructions)
    }

    public func makeSession(tools: [any Tool], transcript: Transcript) throws -> LanguageModelSession {
        try LanguageModelSession(model:binding(tools),tools:tools,transcript:transcript)
    }

    private func binding(_ tools: [any Tool]) throws -> Self {
        guard let ledger else { return self }
        var model = self
        model.ledgerToolNames = try ledger.registeredToolNames(tools)
        return model
    }
}

@available(macOS 27.2, *)
struct PendingToolCall: Sendable {
    let id, name, arguments: String
}

// Ordinary tools consume GeneratedContent directly. Validate the entire SDK
// projection before publishing it, then retain the original for history.
@available(macOS 27.2, *)
actor ToolHistory {
    private struct Entry {
        let name: String, arguments: String, projected: String
    }
    private var calls: [String: Entry] = [:]
    private var inFlight = Set<UUID>()
    private var pruningRequest: UUID?

    static func arguments(_ json: String, removing hostField: String? = nil) throws -> String {
        guard !json.utf8.contains(0), let raw = ks_tool_history_json(json, hostField) else {
            throw InferenceError("Invalid tool history arguments")
        }
        return String(cString:raw)
    }

    func remember(_ group: [PendingToolCall]) throws {
        let entries = try group.map { call in
            let arguments = try Self.arguments(call.arguments)
            let projected = try Self.arguments(GeneratedContent(json:call.arguments).jsonString)
            guard ks_tool_payload_equal(arguments,projected) == 1 else {
                throw InferenceError("Foundation tool arguments cannot be delivered losslessly without a ledger")
            }
            return (call.id, Entry(name:call.name,arguments:arguments,projected:projected))
        }
        for (id, entry) in entries {
            calls[id] = entry
        }
    }

    func replay(id: String, name: String, arguments: String) throws -> String {
        let projected = try Self.arguments(arguments)
        guard let entry = calls[id] else { return projected }
        guard entry.name.utf8.elementsEqual(name.utf8), entry.projected.utf8.elementsEqual(projected.utf8) else {
            throw InferenceError("Modified tool history arguments")
        }
        return entry.arguments
    }

    func beginRequest() -> UUID {
        let id = UUID()
        // Overlapping requests can replay different transcript branches.
        pruningRequest = inFlight.isEmpty ? id : nil
        inFlight.insert(id)
        return id
    }

    func endRequest(_ request: UUID, retaining ids: Set<String>? = nil) {
        inFlight.remove(request)
        guard pruningRequest == request else { return }
        pruningRequest = nil
        if let ids {
            calls = calls.filter { ids.contains($0.key) }
        }
    }
}

@available(macOS 27.2, *)
public struct KernstrideExecutor: LanguageModelExecutor {
    public typealias Model = KernstrideLanguageModel
    public typealias Configuration = UUID
    private typealias Object = [String: Any]
    private let session: UUID
    // Foundation creates one executor per session, even when the model is shared.
    let toolHistory = ToolHistory()
    public init(configuration: UUID) throws { session = configuration }

    private static func text(_ segment: Transcript.Segment) throws -> String {
        switch segment {
        case .text(let part): return part.content
        case .structure(let part): return part.content.jsonString
        default: throw InferenceError("Unsupported non-text transcript entry")
        }
    }
    private static func part(_ segment: Transcript.Segment) throws -> ContentPart {
        if case .attachment(let item) = segment {
            guard case .image(let image) = item.content else { throw InferenceError("Unsupported attachment") }
            let data = NSMutableData()
            guard let target = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
                throw InferenceError("Image encoder")
            }
            CGImageDestinationAddImage(target, image.cgImage,
                [kCGImagePropertyOrientation: image.orientation.rawValue] as CFDictionary)
            guard CGImageDestinationFinalize(target) else { throw InferenceError("Image encoding failed") }
            return .image(dataURL:"data:image/png;base64," + (data as Data).base64EncodedString())
        }
        return .text(try text(segment))
    }
    static func tool(_ definition: Transcript.ToolDefinition, originalSchema: Data?) throws -> FunctionTool {
        let projection = String(decoding:try JSONEncoder().encode(definition.parameters),as:UTF8.self)
        guard let originalSchema else {
            return FunctionTool(name:definition.name,description:definition.description,foundationSchema:projection)
        }
        guard let json = String(data:originalSchema,encoding:.utf8), !json.utf8.contains(0) else {
            throw InferenceError("Invalid inline tool schema")
        }
        return FunctionTool(name:definition.name,description:definition.description,
                            foundationSchema:json,original:true,projection:projection)
    }

    static func renderHistory(_ transcript: Transcript, ledger: KernstrideToolLedger?, toolHistory: ToolHistory)
        async throws -> (input: [ChatItem], historyIDs: Set<String>) {
        var input = [ChatItem]()
        var historyIDs = Set<String>()
        var pending: [Data: (name: String, result: String?)] = [:]
        for entry in transcript {
            switch entry {
            case .instructions(let message):
                input.append(.message(.system, [.text(try message.segments.map(text).joined())]))
            case .prompt(let message):
                input.append(.message(.user, try message.segments.map(part)))
            case .response(let message):
                input.append(.message(.assistant, [.text(try message.segments.map(text).joined())]))
            case .toolCalls(let calls):
                for call in calls {
                    let json = call.arguments.jsonString
                    historyIDs.insert(call.id)
                    let arguments: String, result: String?
                    if let ledger {
                        let history = try await ledger.historyCall(name:call.toolName,callID:call.id,generated:json)
                        arguments = history.arguments
                        result = history.result
                    } else {
                        arguments = try await toolHistory.replay(id:call.id,name:call.toolName,arguments:json)
                        result = nil
                    }
                    guard pending.updateValue((call.toolName, result),forKey:Data(call.id.utf8)) == nil else {
                        throw InferenceError("Duplicate tool history call ID")
                    }
                    input.append(.callJSON(id:call.id,name:call.toolName,arguments:arguments))
                }
            case .toolOutput(let output):
                guard let call = pending.removeValue(forKey:Data(output.id.utf8)),
                      call.name.utf8.elementsEqual(output.toolName.utf8) else {
                    throw InferenceError("Tool history output does not match its call")
                }
                let rendered = try output.segments.map(text).joined()
                if let result = call.result, !result.utf8.elementsEqual(rendered.utf8) {
                    throw InferenceError("Tool history output does not match the ledger receipt")
                }
                input.append(.result(id:output.id, output:call.result ?? rendered))
            default: throw InferenceError("Unsupported transcript entry")
            }
        }
        return (input, historyIDs)
    }

    func render(_ request: LanguageModelExecutorGenerationRequest, model: Model) async throws
        -> (body: ChatRequest, historyIDs: Set<String>) {
        guard request.schema == nil else { throw InferenceError("Guided generation unavailable") }
        if model.ledger != nil, !request.enabledToolDefinitions.isEmpty {
            guard let names = model.ledgerToolNames,
                  request.enabledToolDefinitions.allSatisfy({ names.contains($0.name) }) else {
                throw InferenceError("Ledger tools require a session created with makeSession")
            }
        }
        let (input, historyIDs) = try await Self.renderHistory(request.transcript,ledger:model.ledger,toolHistory:toolHistory)
        let tools = try request.enabledToolDefinitions.map { definition in
            try Self.tool(definition,originalSchema:model.inlineToolSchemas[definition.name])
        }
        let options = request.generationOptions
        var body = ChatRequest(input:input)
        body.tools = tools
        body.foundationUsesLedger = model.ledger != nil
        body.parallelTools = model.parallelTools
        body.temperature = options.temperature ?? 0
        if let count = options.maximumResponseTokens { body.maxOutputTokens = count }
        if let sampling = options.samplingMode {
            switch sampling.kind {
            case .greedy: body.temperature = 0
            case .randomProbabilityThreshold(let p, nil):
                body.temperature = options.temperature ?? 1
                body.topP = p
            default: throw InferenceError("Unsupported sampling mode or seed")
            }
        }
        if let mode = options.toolCallingMode {
            if mode == .required {
                guard model.requiredTools else { throw InferenceError("Required tool probe failed") }
                body.toolChoice = .required
            }
            if mode == .disallowed { body.toolChoice = .none }
        }
        return (body, historyIDs)
    }

    public func respond(to request: LanguageModelExecutorGenerationRequest, model: Model,
                        streamingInto channel: LanguageModelExecutorGenerationChannel) async throws {
        let history = model.ledger == nil ? toolHistory : nil
        let id = await history?.beginRequest()
        do {
            let retained = try await stream(request, model:model, channel:channel)
            if let id { await history?.endRequest(id, retaining:retained) }
        } catch {
            if let id { await history?.endRequest(id) }
            throw error
        }
    }

    private func stream(_ request: LanguageModelExecutorGenerationRequest, model: Model,
                        channel: LanguageModelExecutorGenerationChannel) async throws -> Set<String>? {
        try Task.checkCancellation()
        let allowed = Set(request.enabledToolDefinitions.map(\.name))
        let entry = request.id.uuidString
        var seen = Set<String>()
        var group = [PendingToolCall]()
        let (body, historyIDs) = try await render(request, model:model)
        for try await bytes in model.runtime.events(.chat(body), session: session.uuidString) {
            try Task.checkCancellation()
            guard let event = try JSONSerialization.jsonObject(with: bytes) as? Object else {
                throw InferenceError("Invalid event")
            }
            switch event["type"] as? String {
            case "response.output_text.delta":
                guard let delta = event["delta"] as? String else { throw InferenceError("Invalid delta") }
                await channel.send(.response(entryID:entry,action:.appendText(delta,segmentID:entry,tokenCount:0)))
            case "response.output_item.done":
                guard let item = event["item"] as? Object, item["type"] as? String == "function_call" else { continue }
                guard let name = item["name"] as? String, allowed.contains(name),
                      let id = item["call_id"] as? String, seen.insert(id).inserted,
                      let args = item["arguments"] as? String else {
                    throw InferenceError("Invalid tool call")
                }
                group.append(PendingToolCall(id:id,name:name,arguments:args))
            case "response.completed", "response.incomplete":
                guard let response = event["response"] as? Object, let usage = response["usage"] as? Object,
                      let count = usage["input_tokens"] as? Int, let output = usage["output_tokens"] as? Int,
                      let detail = usage["input_tokens_details"] as? Object, let cached = detail["cached_tokens"] as? Int
                else { throw InferenceError("Missing usage") }
                let completed = event["type"] as? String == "response.completed"
                guard completed || group.isEmpty else { throw InferenceError("Incomplete tool call group") }
                var payloads = [String]()
                if let ledger = model.ledger {
                    for call in group {
                        try Task.checkCancellation()
                        payloads.append(try await ledger.authorize(callID:call.id,name:call.name,arguments:call.arguments))
                    }
                } else {
                    try await toolHistory.remember(group)
                    payloads = group.map(\.arguments)
                }
                for (call, payload) in zip(group,payloads) {
                    try Task.checkCancellation()
                    await channel.send(.toolCalls(entryID:entry+"-tools",action:.toolCall(id:call.id,name:call.name,
                        action:.appendArguments(payload,tokenCount:0))))
                }
                let i = LanguageModelExecutorGenerationChannel.Usage.Input(totalTokenCount:count,cachedTokenCount:cached)
                let o = LanguageModelExecutorGenerationChannel.Usage.Output(totalTokenCount:output,reasoningTokenCount:(usage["output_tokens_details"] as? Object)?["reasoning_tokens"] as? Int ?? 0)
                if seen.isEmpty { await channel.send(.response(entryID:entry,action:.updateUsage(input:i,output:o))) }
                else { await channel.send(.toolCalls(entryID:entry+"-tools",action:.updateUsage(input:i,output:o))) }
                try Task.checkCancellation()
                return completed ? historyIDs.union(seen) : nil
            default: continue
            }
        }
        try Task.checkCancellation()
        throw InferenceError("Interrupted generation")
    }
}
