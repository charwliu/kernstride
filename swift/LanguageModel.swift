import Foundation
import FoundationModels
import ImageIO
import UniformTypeIdentifiers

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
    public init(runtime: KernstrideRuntime, session: UUID = UUID(), ledger: KernstrideToolLedger? = nil) throws {
        guard ledger == nil || ledger?.session == session else { throw InferenceError("Tool session mismatch") }
        self.ledger = ledger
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
}

@available(macOS 27.2, *)
public struct KernstrideExecutor: LanguageModelExecutor {
    public typealias Model = KernstrideLanguageModel
    public typealias Configuration = UUID
    private typealias Object = [String: Any]
    private let session: UUID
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
    // x-order only specifies presentation order. Do not drop schema constraints.
    private static func schema(_ value: Any) -> Any {
        guard var object = value as? Object else { return value }
        object.removeValue(forKey: "x-order")
        if let fields = object["properties"] as? Object { object["properties"] = fields.mapValues(schema) }
        if let items = object["items"] { object["items"] = schema(items) }
        if let any = object["anyOf"] as? [Any] { object["anyOf"] = any.map(schema) }
        return object
    }
    static func render(_ request: LanguageModelExecutorGenerationRequest, model: Model) async throws -> ChatRequest {
        guard request.schema == nil else { throw InferenceError("Guided generation unavailable") }
        var input = [ChatItem]()
        for entry in request.transcript {
            switch entry {
            case .instructions(let message):
                input.append(.message(.system, [.text(try message.segments.map(text).joined())]))
            case .prompt(let message):
                input.append(.message(.user, try message.segments.map(part)))
            case .response(let message):
                input.append(.message(.assistant, [.text(try message.segments.map(text).joined())]))
            case .toolCalls(let calls):
                for call in calls {
                    var json = call.arguments.jsonString
                    if let ledger = model.ledger {
                        json = try await ledger.originalPayload(name:call.toolName, callID:call.id, generated:json)
                    }
                    var args = try KernstrideToolLedger.arguments(Data(json.utf8))
                    args.removeValue(forKey:KernstrideToolLedger.field)
                    input.append(.call(id:call.id, name:call.toolName, arguments:try args.mapValues(ChatValue.fromJSON)))
                }
            case .toolOutput(let output):
                input.append(.result(id:output.id, output:try output.segments.map(text).joined()))
            default: throw InferenceError("Unsupported transcript entry")
            }
        }
        let tools: [FunctionTool] = try request.enabledToolDefinitions.map { tool in
            guard var value = try JSONSerialization.jsonObject(with: JSONEncoder().encode(tool.parameters)) as? Object else {
                throw InferenceError("Tool schema")
            }
            if var props = value["properties"] as? Object {
                props.removeValue(forKey:KernstrideToolLedger.field)
                value["properties"] = props
                value["required"] = (value["required"] as? [String] ?? []).filter { $0 != KernstrideToolLedger.field }
            }
            guard let fields = schema(value) as? Object else { throw InferenceError("Invalid tool schema") }
            return FunctionTool(name:tool.name, description:tool.description,
                                parameters:try fields.mapValues(ChatValue.fromJSON), strict:false)
        }
        let options = request.generationOptions
        var body = ChatRequest(input:input)
        body.tools = tools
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
        return body
    }

    public func respond(to request: LanguageModelExecutorGenerationRequest, model: Model,
                        streamingInto channel: LanguageModelExecutorGenerationChannel) async throws {
        let allowed = Set(request.enabledToolDefinitions.map(\.name))
        let entry = request.id.uuidString
        var seen = Set<String>()
        for try await bytes in model.runtime.events(.chat(try await Self.render(request, model:model)), session: session.uuidString) {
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
                let payload: String
                if let ledger = model.ledger {
                    payload = try await ledger.authorize(callID:id,name:name,arguments:args)
                } else {
                    _ = try KernstrideToolLedger.arguments(Data(args.utf8))
                    payload = args
                }
                await channel.send(.toolCalls(entryID:entry+"-tools",action:.toolCall(id:id,name:name,
                    action:.appendArguments(payload,tokenCount:0))))
            case "response.completed", "response.incomplete":
                guard let response = event["response"] as? Object, let usage = response["usage"] as? Object,
                      let count = usage["input_tokens"] as? Int, let output = usage["output_tokens"] as? Int,
                      let detail = usage["input_tokens_details"] as? Object, let cached = detail["cached_tokens"] as? Int
                else { throw InferenceError("Missing usage") }
                let i = LanguageModelExecutorGenerationChannel.Usage.Input(totalTokenCount:count,cachedTokenCount:cached)
                let o = LanguageModelExecutorGenerationChannel.Usage.Output(totalTokenCount:output,reasoningTokenCount:(usage["output_tokens_details"] as? Object)?["reasoning_tokens"] as? Int ?? 0)
                if seen.isEmpty { await channel.send(.response(entryID:entry,action:.updateUsage(input:i,output:o))) }
                else { await channel.send(.toolCalls(entryID:entry+"-tools",action:.updateUsage(input:i,output:o))) }
                return
            default: continue
            }
        }
        throw InferenceError("Interrupted generation")
    }
}
