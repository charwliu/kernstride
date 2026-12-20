import Foundation
import FoundationModels
import KernStrideInference

@Generable
struct StatusQuery {
    var task: String
}
actor Counter {
    var calls = 0
    func invoke() -> String {
        calls += 1
        return "KS_VERIFIED_5821"
    }
}
// These two fixtures request plain text, without tools.
private struct ChatEvents {
    var index = 0
    var id: String?
    var answer = ""
    var reasoning = 0
    var done = false

    mutating func accept(_ event: [String:Any]) throws {
        guard !done, let type = event["type"] as? String,
              let seq = event["sequence_number"] as? NSNumber,
              ["i","q","Q"].contains(String(cString:seq.objCType)), seq == NSNumber(value:index)
        else { throw InferenceError("Unexpected chat event sequence") }
        defer { index += 1 }
        if index < 2 || type == "response.completed" || type == "response.incomplete" {
            guard let response = event["response"] as? [String:Any],
                  let key = response["id"] as? String, !key.isEmpty, id == nil || key == id,
                  let status = response["status"] as? String,
                  let output = response["output"] as? [[String:Any]]
            else { throw InferenceError("Invalid response envelope") }
            id = key
            if index < 2 {
                guard type == (index == 0 ? "response.created" : "response.in_progress"),
                      status == "in_progress", output.isEmpty else { throw InferenceError("Missing chat start") }
                return
            }
            guard type == "response." + status,
                  let usage = response["usage"] as? [String:Any],
                  let details = usage["output_tokens_details"] as? [String:Any],
                  let count = details["reasoning_tokens"] as? NSNumber,
                  ["i","q","Q"].contains(String(cString:count.objCType)), let tokens = count as? Int, tokens >= 0
            else { throw InferenceError("Invalid chat terminal") }
            if !output.isEmpty || !answer.isEmpty {
                guard output.count == 1, output[0]["type"] as? String == "message",
                      output[0]["status"] as? String == status,
                      let content = output[0]["content"] as? [[String:Any]], content.count == 1,
                      content[0]["type"] as? String == "output_text", content[0]["text"] as? String == answer
                else { throw InferenceError("Chat output differs from deltas") }
            }
            reasoning = tokens
            done = true
        } else if type == "response.output_text.delta", let delta = event["delta"] as? String {
            answer += delta
        } else if !["response.output_item.added","response.content_part.added","response.output_text.done",
                    "response.content_part.done","response.output_item.done"].contains(type) {
            throw InferenceError("Unexpected text response event")
        }
    }

    static func read(_ events: AsyncThrowingStream<Data,Error>) async throws -> ChatEvents {
        var state = ChatEvents()
        for try await data in events {
            guard let event = try JSONSerialization.jsonObject(with:data) as? [String:Any]
            else { throw InferenceError("Invalid response event") }
            try state.accept(event)
        }
        guard state.done else { throw InferenceError("Missing chat terminal") }
        return state
    }

    static func mutations() throws {
        let start: [String:Any] = ["id":"r", "status":"in_progress", "output":[]]
        var state = ChatEvents()
        try state.accept(["type":"response.created", "sequence_number":0, "response":start])
        try state.accept(["type":"response.in_progress", "sequence_number":1, "response":start])
        var probe = state
        let delta: [String:Any] = ["type":"response.function_call_arguments.delta", "sequence_number":2, "delta":"12"]
        precondition((try? probe.accept(delta)) == nil && probe.answer.isEmpty)
        let result: [String:Any] = ["id":"r", "status":"incomplete", "output":[],
                                    "usage":["output_tokens_details":["reasoning_tokens":0]]]
        try state.accept(["type":"response.incomplete", "sequence_number":2, "response":result])
        precondition((try? state.accept(["type":"response.incomplete", "sequence_number":3, "response":result])) == nil)
        precondition((try? state.accept(["type":"response.output_text.delta", "sequence_number":3, "delta":"12"])) == nil)
    }
}

@Generable
struct NestedStatusQuery {
    var query: StatusQuery
    var alternatives: [StatusQuery]
}

@available(macOS 27.2, *)
func exactToolHistoryAndSchema() async throws {
    let json = #"{"n":9007199254740992.0,"é":1,"arr":[{"e\u0301":2,"n":42.0}]}"#
    let framework = try GeneratedContent(json:json).jsonString
    let history = ToolHistory()
    try await history.remember([.init(id:"exact",name:"read",arguments:json)])
    let args = try await history.replay(id:"exact",name:"read",arguments:framework)
    guard args.contains("9007199254740992.0"), args.contains("42.0"),
          args.utf8.contains(0xcc), args.utf8.contains(0xc3)
    else { throw InferenceError("Exact tool argument replay") }
    do {
        _ = try await history.replay(id:"exact",name:"read",arguments:#"{"n":0}"#)
        throw InferenceError("Modified tool history accepted",code:500)
    } catch let error as InferenceError where error.code == 400 {}
    for (original, changed) in [
        ("{\"caf\u{00e9}\":1}", "{\"cafe\u{0301}\":1}"),
        ("{\"name\":\"caf\u{00e9}\"}", "{\"name\":\"cafe\u{0301}\"}"),
    ] {
        try await history.remember([.init(id:"unicode",name:"read",arguments:original)])
        let projected = try GeneratedContent(json:original).jsonString
        let saved = try await history.replay(id:"unicode",name:"read",arguments:projected)
        guard saved.utf8.elementsEqual(original.utf8),
              (try? await history.replay(id:"unicode",name:"read",arguments:changed)) == nil else {
            throw InferenceError("Tool history accepted different UTF-8")
        }
    }
    for invalid in [
        #"{"n":9007199254740993}"#,
        #"{"nested":[18446744073709551615]}"#,
        #"{"é":1,"e\u0301":2}"#,
        #"{"nested":[{"é":1,"e\u0301":2}]}"#,
    ] {
        do {
            try await history.remember([.init(id:"first",name:"read",arguments:#"{"n":4}"#),
                                        .init(id:"second",name:"read",arguments:invalid)])
            throw InferenceError("Lossy SDK call accepted",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description.contains("losslessly without a ledger") else { throw error }
        }
        // A failed group must not bind even its representable prefix.
        let untouched = try await history.replay(id:"first",name:"read",arguments:#"{"n":5}"#)
        guard untouched == #"{"n":5}"# else { throw InferenceError("Failed group changed history") }
    }
    let first = await history.beginRequest()
    let second = await history.beginRequest()
    await history.endRequest(first,retaining:[])
    await history.endRequest(second,retaining:[])
    let afterOverlap = try await history.replay(id:"exact",name:"read",arguments:framework)
    guard args.utf8.elementsEqual(afterOverlap.utf8) else {
        throw InferenceError("Concurrent transcript lost exact history")
    }
    let completed = await history.beginRequest()
    await history.endRequest(completed,retaining:["exact"])
    let pruned = try await history.replay(id:"unicode",name:"read",arguments:#"{"name":"new"}"#)
    guard pruned == #"{"name":"new"}"# else { throw InferenceError("Obsolete history was retained") }
    var request = ChatRequest(input:[.message(.user,[.text("hi")]),
                                     .callJSON(id:"exact",name:"read",arguments:args),
                                     .result(id:"exact",output:"ok")])
    let encoded = try JSONEncoder().encode(NestedStatusQuery.generationSchema)
    request.tools = [FunctionTool(name:"read",description:"Read",foundationSchema:String(decoding:encoded,as:UTF8.self))]
    let wire = try request.encode()
    guard let jsonWire = try JSONSerialization.jsonObject(with:wire) as? [String:Any],
          let tools = jsonWire["tools"] as? [[String:Any]],
          let schema = tools.first?["parameters"] as? [String:Any], schema["$defs"] == nil,
          let properties = schema["properties"] as? [String:Any],
          let query = properties["query"] as? [String:Any], query["properties"] != nil,
          let alternatives = properties["alternatives"] as? [String:Any],
          let items = alternatives["items"] as? [String:Any], items["properties"] != nil,
          let input = jsonWire["input"] as? [[String:Any]], input[1]["arguments"] as? String == args
    else { throw InferenceError("Resolved tool schema and exact argument encoding") }
    request.tools = [FunctionTool(name:"bad",description:"Recursive",
                                  foundationSchema:##"{"type":"object","properties":{"x":{"$ref":"#/$defs/a"}},"$defs":{"a":{"$ref":"#/$defs/a"}}}"##)]
    do {
        _ = try request.encode()
        throw InferenceError("Recursive schema accepted",code:500)
    } catch let error as InferenceError where error.code == 400 {}
}

@available(macOS 27.2, *)
func foundationDefinitionNames() throws {
    typealias Object = [String: Any]
    func object(_ properties: Object) -> Object {
        ["type":"object", "properties":properties, "required":Array(properties.keys).sorted(),
         "additionalProperties":false]
    }
    func definition(_ schema: Object) throws -> Transcript.ToolDefinition {
        let bytes = try JSONSerialization.data(withJSONObject:schema,options:.sortedKeys)
        let parameters = try JSONDecoder().decode(GenerationSchema.self,from:bytes)
        return Transcript.ToolDefinition(name:"read",description:"Read",parameters:parameters)
    }
    func encode(_ tool: FunctionTool) throws -> Object {
        var request = ChatRequest(input:[.message(.user,[.text("hi")])])
        request.tools = [tool]
        guard let body = try JSONSerialization.jsonObject(with:request.encode()) as? Object,
              let tools = body["tools"] as? [Object],
              let schema = tools.first?["parameters"] as? Object
        else { throw InferenceError("Foundation tool schema encoding") }
        return schema
    }
    func expectRejection(_ tool: FunctionTool, message: String) throws {
        do {
            _ = try encode(tool)
            throw InferenceError("Accepted ambiguous schema",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description.contains(message) else { throw error }
        }
    }

    let first = object(["first":["type":"string"]])
    let second = object(["second":["type":"integer"]])
    for key in ["zone/name", "zone//name", "t~n", "t~0n", "t~1n", "t~2n", "é", "%2F"] {
        let original = object([key:first])
        let schema = try encode(KernstrideExecutor.tool(definition(original),originalSchema:nil))
        guard let properties = schema["properties"] as? Object,
              let nested = properties[key] as? Object,
              let fields = nested["properties"] as? Object, fields["first"] != nil
        else { throw InferenceError("Foundation definition key was not resolved") }
    }
    let escaped = ##"{"type":"object","properties":{"x":{"$ref":"#/$defs/a~1b~0c"}},"$defs":{"a/b~c":{"type":"string"}}}"##
    let resolved = try encode(FunctionTool(name:"read",description:"Read",foundationSchema:escaped))
    guard let properties = resolved["properties"] as? Object, let x = properties["x"] as? Object,
          x["type"] as? String == "string" else { throw InferenceError("Escaped pointer not resolved") }
    let ambiguous = ##"{"type":"object","properties":{"x":{"$ref":"#/$defs/a~1b"}},"$defs":{"a/b":{"type":"string"},"a~1b":{"type":"integer"}}}"##
    try expectRejection(FunctionTool(name:"read",description:"Read",foundationSchema:ambiguous),
                        message:"Ambiguous Foundation schema definition reference")

    let same = ambiguous.replacingOccurrences(of:#"{"type":"integer"}"#,with:#"{"type":"string"}"#)
    _ = try encode(FunctionTool(name:"read",description:"Read",foundationSchema:same))

    for (ref,key) in [("#/$defs/a%20b","a b"), ("#/%24defs/%C3%A9","é"),
                      ("#/$defs/a%7E1b","a/b"), ("#/$defs/a%2520b","a%20b"),
                      ("#/$defs/a%zzb","a%zzb"), ("#/$defs/a%2Fb","a%2Fb")] {
        let source: Object = ["type":"object","properties":["x":["$ref":ref]],
                              "$defs":[key:["type":"integer"]]]
        let raw = String(decoding:try JSONSerialization.data(withJSONObject:source),as:UTF8.self)
        let schema = try encode(FunctionTool(name:"read",description:"Read",foundationSchema:raw))
        guard let fields = schema["properties"] as? Object, let x = fields["x"] as? Object,
              x["type"] as? String == "integer" else { throw InferenceError("URI definition not resolved") }
    }
    let percentConflict = ##"{"type":"object","properties":{"x":{"$ref":"#/$defs/a%20b"}},"$defs":{"a b":{"type":"string"},"a%20b":{"type":"integer"}}}"##
    try expectRejection(FunctionTool(name:"read",description:"Read",foundationSchema:percentConflict),
                        message:"Ambiguous Foundation schema definition reference")
    let percentSame = percentConflict.replacingOccurrences(of:#"{"type":"integer"}"#,with:#"{"type":"string"}"#)
    _ = try encode(FunctionTool(name:"read",description:"Read",foundationSchema:percentSame))
    let percentSeparator = ##"{"type":"object","properties":{"x":{"$ref":"#/$defs/a%2Fb"}},"$defs":{"a/b":{"type":"string"}}}"##
    try expectRejection(FunctionTool(name:"read",description:"Read",foundationSchema:percentSeparator),
                        message:"Unknown Foundation schema definition")

    let nested = object(["a.properties.b":first, "a":object(["b":second])])
    let array = object(["a.items":first, "a":["type":"array","items":second]])
    for original in [nested,array] {
        let tool = try definition(original)
        try expectRejection(KernstrideExecutor.tool(tool,originalSchema:nil),message:"Colliding Foundation schema paths")
        let data = try JSONSerialization.data(withJSONObject:original,options:.sortedKeys)
        try expectRejection(KernstrideExecutor.tool(tool,originalSchema:data),
                            message:"Original inline schema does not match Foundation projection")
    }

    var namedFirst = first
    var namedSecond = second
    namedFirst["title"] = "Shared"
    namedSecond["title"] = "Shared"
    let original = object(["a":namedFirst,"b":namedSecond])
    let tool = try definition(original)
    let emitted = try encode(KernstrideExecutor.tool(tool,originalSchema:nil))
    guard let aliases = emitted["properties"] as? Object,
          let a = aliases["a"] as? Object, let b = aliases["b"] as? Object,
          try JSONSerialization.data(withJSONObject:a,options:.sortedKeys) ==
              JSONSerialization.data(withJSONObject:b,options:.sortedKeys)
    else { throw InferenceError("Expected the SDK to merge repeated titles") }
    let identityError = "Original inline schema does not match Foundation projection"
    let exact = try JSONSerialization.data(withJSONObject:original,options:.sortedKeys)
    try expectRejection(KernstrideExecutor.tool(tool,originalSchema:exact),message:identityError)
    let shared: [(Object, Object)] = [
        (object(["a":namedFirst,"b":namedFirst]),original),
        (object(["a.properties.b":first,"a":object(["b":first])]),nested),
        (object(["a.items":first,"a":["type":"array","items":first]]),array),
    ]
    for (matching, different) in shared {
        let sharedTool = try definition(matching)
        let source = try JSONSerialization.data(withJSONObject:matching)
        _ = try encode(KernstrideExecutor.tool(sharedTool,originalSchema:source))
        let stale = try JSONSerialization.data(withJSONObject:different)
        try expectRejection(KernstrideExecutor.tool(sharedTool,originalSchema:stale),message:identityError)
    }
    var staleWrapper = original
    staleWrapper["required"] = [String]()
    var staleMember = object(["changed":["type":"boolean"]])
    staleMember["title"] = "Shared"
    for changed in [staleWrapper, object(["a":staleMember,"b":staleMember])] {
        let source = try JSONSerialization.data(withJSONObject:changed)
        try expectRejection(KernstrideExecutor.tool(tool,originalSchema:source),message:identityError)
    }

    func notationFree(_ value: Any) -> Any {
        if var object = value as? Object {
            object.removeValue(forKey:"title")
            return object.mapValues(notationFree)
        }
        if let array = value as? [Any] { return array.map(notationFree) }
        return value
    }
    for source in [nested,array,original] {
        let data = try JSONSerialization.data(withJSONObject:source,options:.sortedKeys)
        let parameters = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:data)
        let safeTool = Transcript.ToolDefinition(name:"read",description:"Read",parameters:parameters)
        let safe = try encode(KernstrideExecutor.tool(safeTool,originalSchema:nil))
        guard try JSONSerialization.data(withJSONObject:notationFree(safe),options:.sortedKeys) ==
                  JSONSerialization.data(withJSONObject:notationFree(source),options:.sortedKeys)
        else { throw InferenceError("SDK lost constraints despite unique definition names") }
        let bound = try encode(KernstrideExecutor.tool(safeTool,originalSchema:data))
        guard try JSONSerialization.data(withJSONObject:bound,options:.sortedKeys) == data else {
            throw InferenceError("Rebuilt Foundation projection did not preserve its original schema")
        }
    }
}

private func foundationProjectionWireShapes() throws {
    typealias Object = [String: Any]
    let fresh: Object = ["type":"object","properties":["x":["type":"string","enum":["fresh"]]],
                         "required":["x"],"additionalProperties":false]
    let stale: Object = ["type":"object","properties":["x":["type":"string","enum":["stale"]]],
                         "required":["x"],"additionalProperties":false]
    func encode(_ value: Any) throws -> String {
        String(decoding:try JSONSerialization.data(withJSONObject:value),as:UTF8.self)
    }
    func bridge(_ projection: Any, _ source: Object) throws -> Object {
        let input = try encode(["tools":[["type":"function","name":"read","parameters":projection,
                                         "inline_parameters":try encode(source)]]])
        guard let result = ks_foundation_request_json(input,nil) else { throw InferenceError.current() }
        let body = try JSONSerialization.jsonObject(with:Data(String(cString:result).utf8)) as? Object
        guard let tools = body?["tools"] as? [Object], let tool = tools.first,
              tool["inline_parameters"] == nil, let schema = tool["parameters"] as? Object else {
            throw InferenceError("Missing resolved Foundation declaration")
        }
        return schema
    }
    for projection: Any in [fresh, try encode(fresh)] {
        _ = try bridge(projection,fresh)
        do {
            _ = try bridge(projection,stale)
            throw InferenceError("Foundation wire shape accepted stale assertions",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
        }
    }
    for invalid: Any in [NSNull(), 1, false, [String](), "null", "1", "false", "[]", "{"] {
        do {
            _ = try bridge(invalid,fresh)
            throw InferenceError("Invalid Foundation projection accepted",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Invalid Foundation schema projection" else { throw error }
        }
    }
    _ = try bridge(Object(),fresh)
}

private func foundationRequestEnvelope() throws {
    typealias Object = [String: Any]
    func encode(_ value: Any) throws -> String {
        String(decoding:try JSONSerialization.data(withJSONObject:value,options:[.fragmentsAllowed,.sortedKeys]),as:UTF8.self)
    }
    func bridge(_ input: Any) throws -> Object {
        let encoded = try encode(input)
        guard let result = ks_foundation_request_json(encoded,nil) else { throw InferenceError.current() }
        guard let body = try JSONSerialization.jsonObject(with:Data(String(cString:result).utf8)) as? Object else {
            throw InferenceError("Missing Foundation request")
        }
        return body
    }
    func reject(_ input: Any, _ message: String) throws {
        do {
            _ = try bridge(input)
            throw InferenceError("Accepted an invalid Foundation request",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == message else { throw error }
        }
    }
    func tool(_ parameters: Any) -> Object {
        ["type":"function","name":"read","parameters":parameters]
    }
    func namespace(_ tools: Any) -> Object {
        ["type":"namespace","name":"reports","tools":tools]
    }
    let defaultTool: Object = ["type":"function","name":"read"]
    for valid: Object in [[:], ["tools":NSNull()], ["tools":[Object]()], ["tools":[defaultTool]],
                          ["tools":[namespace([defaultTool])]]] {
        guard try encode(bridge(valid)) == encode(valid) else {
            throw InferenceError("Bridge changed omitted or default tool declarations")
        }
    }
    for bad: Any in [NSNull(), [String](), false, 1, "request"] { try reject(bad,"JSON") }
    for bad: Any in [Object(), 1, false, "tools"] { try reject(["tools":bad],"tools") }
    for bad: Any in [NSNull(), [String](), false, 1, "tool"] {
        try reject(["tools":[bad]],"tools[0]")
        try reject(["tools":[namespace([bad])]],"tools[0].tools[0]")
        try reject(["tools":[tool(bad)]],"tools[0].parameters")
    }
    for bad: Any in [NSNull(), Object(), 1, false, "tools"] {
        try reject(["tools":[namespace(bad)]],"tools[0].tools")
    }
    try reject(["tools":[["type":"namespace","name":"reports"]]],"tools[0].tools")

    let original: Object = ["type":"object","properties":["n":["type":"integer","enum":[1]]],
                            "required":["n"],"additionalProperties":false]
    let source = try encode(original)
    guard let generated = ks_foundation_unique_titles_json(source),
          let marker = try JSONSerialization.jsonObject(with:Data(String(cString:generated).utf8)) as? Object,
          let title = marker["title"] as? String else {
        throw InferenceError("Missing Foundation source marker")
    }
    func object(_ field: Object) -> Object {
        ["type":"object","properties":["x":field],"required":["x"],"additionalProperties":false]
    }
    let reserved = "<|vision_start|>"
    let markedFields: [Object] = [
        ["type":"string","title":reserved],
        ["type":"string","description":reserved],
        ["type":"string","default":reserved],
        ["type":"string","examples":[reserved]],
        ["type":"string","const":reserved],
        ["type":"string","enum":["ok",reserved]],
        ["type":"object","const":["nested":[reserved]]],
    ]
    for parameters in markedFields.map(object) {
        let encoded = try encode(parameters).replacingOccurrences(of:"<",with:"\\u003c")
        guard ks_foundation_unique_titles_json(encoded) == nil, ks_error_code() == 400,
              String(cString:ks_error_message()) == "parameters" else {
            throw InferenceError("Foundation constructor accepted a reserved media marker")
        }
        let inline = ["type":"function","name":"read","inline_parameters":encoded]
        for schema: Any in [parameters,encoded] {
            try reject(["tools":[tool(schema)]],"tools[0].parameters")
            try reject(["tools":[namespace([tool(schema)])]],"tools[0].tools[0].parameters")
        }
        try reject(["tools":[inline]],"parameters")
        try reject(["tools":[namespace([inline])]],"parameters")
    }
    let byReference: Object = [
        "type":"object","properties":["x":["$ref":"#/$defs/Field"]],
        "$defs":["Field":["type":"string","description":reserved]],
    ]
    try reject(["tools":[tool(byReference)]],"tools[0].parameters")
    for token in [reserved,"<|vision_end|>","<|vision_pad|>","<|image_pad|>","<|video_pad|>"] {
        var function = defaultTool
        function["description"] = token
        try reject(["tools":[function]],"tools[0].description")
        try reject(["tools":[namespace([function])]],"tools[0].tools[0].description")
        var describedNamespace = namespace([defaultTool])
        describedNamespace["description"] = token
        try reject(["tools":[describedNamespace]],"tools[0].description")
    }
    _ = try bridge(["tools":[tool(object(["type":"string","default":"<|vision_start"]))]])
    var discarded = tool(object(["type":"string","description":reserved]))
    discarded["inline_parameters"] = try encode(object(["type":"string"]))
    _ = try bridge(["tools":[discarded]])
    let projections: [Object] = [
        marker,
        object(marker),
        object(["type":"array","items":marker]),
        object(["type":"object","additionalProperties":marker]),
        object(["anyOf":[marker,["type":"null"]]]),
        ["type":"object","properties":["x":["$ref":"#/$defs/"+title]],"$defs":[title:marker]]
    ]
    for projection in projections {
        for parameters: Any in [projection, try encode(projection)] {
            for wrapped in [tool(parameters),namespace([tool(parameters)])] {
                try reject(["tools":[wrapped]],"Foundation tool projection requires the original inline schema")
            }
        }
    }
    let data = object(["type":"object","default":marker,"examples":[marker]])
    let plain = ["tools":[tool(data)]]
    guard try encode(bridge(plain)) == encode(plain) else {
        throw InferenceError("Projection validation traversed literal data")
    }
    var referencing = object(["$ref":"#/$defs/Text"])
    referencing["$defs"] = ["Text":["type":"string"]]
    let expected = ["tools":[namespace([tool(object(["type":"string"]))])]]
    for parameters: Any in [referencing, try encode(referencing)] {
        guard try encode(bridge(["tools":[namespace([tool(parameters)])]])) == encode(expected) else {
            throw InferenceError("Bridge did not expand the namespace tool's local definition")
        }
    }
    let inlineOnly = ["tools":[["type":"function","name":"read","inline_parameters":source]]]
    guard try encode(bridge(inlineOnly)) == encode(["tools":[tool(original)]]) else {
        throw InferenceError("Bridge did not preserve the inline-only schema")
    }
    let rawMarker = marker.merging(["type":"object"]) { current, _ in current }
    var withOrder = original
    withOrder["x-order"] = ["n"]
    for (inline, path) in [(rawMarker,"parameters"), (object(marker),"parameters.properties.x"),
                           (withOrder,"parameters.x-order"), (referencing,"parameters.$defs"),
                           (object(["$ref":"#/$defs/Text"]),"parameters.properties.x.$ref")] {
        let declaration = ["type":"function","name":"read","inline_parameters":try encode(inline)]
        try reject(["tools":[declaration]],path)
        guard ks_foundation_unique_titles_json(try encode(inline)) == nil,
              ks_error_code() == 400, String(cString:ks_error_message()) == path else {
            throw InferenceError("Inline validation disagrees with the projection constructor")
        }
    }
    let namedData = object(["type":"object","default":["$defs":marker,"x-order":["data"]]])
    let dataOnly = ["tools":[["type":"function","name":"read","inline_parameters":try encode(namedData)]]]
    guard try encode(bridge(dataOnly)) == encode(["tools":[tool(namedData)]]) else {
        throw InferenceError("Inline validation changed annotation data")
    }
    var lifted = (marker["anyOf"] as! [Object])[0]
    lifted["title"] = marker["title"]
    lifted["description"] = marker["description"]
    var extended = marker
    extended["anyOf"] = (marker["anyOf"] as! [Object]) + [["type":"object","additionalProperties":false]]
    for changed in [lifted,extended] {
        let sdk = try JSONDecoder().decode(GenerationSchema.self,from:Data(try encode(changed).utf8))
        let encoded = String(decoding:try JSONEncoder().encode(sdk),as:UTF8.self)
        try reject(["tools":[tool(encoded)]],"Foundation tool projection requires the original inline schema")
        try reject(["tools":[["type":"function","name":"read","parameters":encoded,"inline_parameters":source]]],
                   "Rebuild the modified Foundation projection from its original inline schema")
    }
    var withSource = tool(marker)
    withSource["inline_parameters"] = source
    let resolved = try bridge(["tools":[namespace([withSource])]])
    guard let containers = resolved["tools"] as? [Object],
          let children = containers.first?["tools"] as? [Object],
          let schema = children.first?["parameters"] as? Object,
          try encode(schema) == source, children.first?["inline_parameters"] == nil else {
        throw InferenceError("Namespace tool lost its original schema")
    }
}

@available(macOS 27.2, *)
func foundationProjectionConstraints() throws {
    let rules = [
        #"{"type":"integer","minimum":2,"anyOf":[{"type":"integer"},{"type":"string"}]}"#,
        #"{"type":"object","required":["common"],"properties":{"common":{"type":"integer"},"a":{"type":"string"}},"additionalProperties":false,"anyOf":[{"type":"object","required":["a"],"properties":{"a":{"type":"string"}}}]}"#,
        #"{"type":"object","required":["known"],"properties":{"known":{"type":"integer"}},"additionalProperties":{"type":"string"}}"#,
        #"{"type":"integer","enum":[1,2]}"#,
        #"{"type":"boolean","enum":[true]}"#,
        #"{"type":"array","items":{"type":"integer"},"enum":[[1],[2]]}"#,
        #"{"enum":[1,false]}"#,
        #"{"title":"Choice","anyOf":[{"type":"string"},{"type":"number"}],"enum":["a"]}"#,
        #"{"type":"integer","minimum":1.5}"#,
        #"{"const":9007199254740993}"#,
        #"{"const":true}"#,
        #"{"const":null}"#,
        #"{"const":{"x":"value"}}"#,
        #"{"type":"array","const":[1,false]}"#,
        #"{"type":"integer","maximum":18446744073709551615}"#,
        #"{"type":"integer","maximum":18446744073709551615.0}"#,
        #"{"type":"object","additionalProperties":true}"#,
        #"{"type":"object","properties":{"known":{"type":"string"}}}"#,
        #"{"type":"object","required":["dynamic"],"additionalProperties":true}"#,
        #"{"type":["null","string"]}"#,
        #"{"type":["object","null"],"properties":{"label":{"type":"string"}},"additionalProperties":true}"#,
        #"{"type":["array","null"],"items":{"type":"integer"},"minItems":1}"#,
        #"{"type":["array","string"]}"#,
        #"{"type":["integer","number"],"minimum":9007199254740993.0}"#,
        #"{"type":"number","minimum":9007199254740993.0}"#,
        #"{"type":"number","maximum":9007199254740993}"#
    ]
    let lengths = ["minItems","maxItems"].flatMap { key in
        ["9223372036854775808","18446744073709551615"].map { literal in
            #"{"type":"array","items":{"type":"integer"},""# + key + #"":"# + literal + "}"
        }
    }
    for rule in rules + lengths {
        let original = #"{"type":"object","properties":{"x":"# + rule + #"},"required":["x"],"additionalProperties":false}"#
        let bytes = Data(original.utf8)
        let parameters = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:bytes)
        let definition = Transcript.ToolDefinition(name:"read",description:"Read",parameters:parameters)
        var request = ChatRequest(input:[.message(.user,[.text("hi")])])
        request.tools = [try KernstrideExecutor.tool(definition,originalSchema:nil)]
        do {
            _ = try request.encode()
            throw InferenceError("Projected schema accepted without its original",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description.contains("requires the original inline schema") else { throw error }
        }
        request.tools = [try KernstrideExecutor.tool(definition,originalSchema:bytes)]
        let wire = String(decoding:try request.encode(),as:UTF8.self)
        // Engine JSON preserves numeric lexemes even when the SDK cannot
        // represent them. Inspect the encoded bytes before Foundation parses them.
        for token in ["9007199254740993", "18446744073709551615.0", "18446744073709551615"] where rule.contains(token) {
            guard wire.contains(token) else { throw InferenceError("Original numeric schema constraint lost") }
        }
        if rule.contains("enum") && !wire.contains("\"enum\"") {
            throw InferenceError("Original enum not passed to the native request")
        }
        for key in ["minItems","maxItems"] where rule.contains(key) {
            guard let originalBound = rule.split(separator:":").last?.dropLast(),
                  wire.contains("\"\(key)\":\(originalBound)") else {
                throw InferenceError("Original array length spelling lost")
            }
        }
    }
    let data = Data(#"{"type":"object","additionalProperties":false,"properties":{"x":{"type":"string","enum":["a","b"]}}}"#.utf8)
    let schema = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:data)
    let definition = Transcript.ToolDefinition(name:"read",description:"Read",parameters:schema)
    var request = ChatRequest(input:[.message(.user,[.text("hi")])])
    request.tools = [try KernstrideExecutor.tool(definition,originalSchema:nil)]
    guard String(decoding:try request.encode(),as:UTF8.self).contains(#""enum":["a","b"]"#)
    else { throw InferenceError("SDK-compatible string enum dropped") }

    for (rule, expected) in [
        (#"{"type":"number","minimum":0.1}"#, #""minimum":0.1"#),
        (#"{"type":"object","additionalProperties":{"type":"string"}}"#, #""additionalProperties":{"type":"string"}"#),
        (#"{"type":"object","properties":{},"additionalProperties":{"type":"string"}}"#, #""additionalProperties":{"type":"string"}"#),
        (#"{"type":"string","const":"yes"}"#, #""const":"yes""#),
        (#"{"anyOf":[{"type":"integer"},{"type":"string"}]}"#, #""anyOf""#),
        (#"{"type":"array","items":{"type":"integer"},"minItems":9007199254740993}"#, #""minItems":9007199254740993"#),
        (#"{"type":"array","items":{"type":"integer"},"maxItems":9223372036854775807}"#, #""maxItems":9223372036854775807"#),
        (#"{"type":"array","items":{"type":"integer"},"minItems":-0}"#, #""minItems":0"#),
    ] {
        let source = Data((#"{"type":"object","additionalProperties":false,"properties":{"x":"# + rule + #"}}"#).utf8)
        let parameters = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:source)
        let definition = Transcript.ToolDefinition(name:"read",description:"Read",parameters:parameters)
        var typed = ChatRequest(input:[.message(.user,[.text("hi")])])
        typed.tools = [try KernstrideExecutor.tool(definition,originalSchema:nil)]
        let text = String(decoding:try typed.encode(),as:UTF8.self)
        guard text.contains(expected)
        else { throw InferenceError("Representable Foundation schema constraint dropped") }
    }
}

@available(macOS 27.2, *)
func foundationOriginalValidationAndArrayShape() throws {
    let unknown = ["format", "minLength", "maxLength", "uniqueItems", "prefixItems", "contains",
                   "multipleOf", "exclusiveMinimum", "exclusiveMaximum", "maxProperties",
                   "minProperties", "dependentRequired", "dependentSchemas", "patternProperties",
                   "propertyNames", "oneOf", "allOf", "not", "if", "then", "else",
                   "unevaluatedItems", "unevaluatedProperties", "pattern", "minContains", "maxContains"]
    for keyword in unknown {
        let probes: [(String, String)] = [
            (#"{"type":"object","properties":{"x":{"type":"string",""# + keyword + #"":"ignored"}}}"#,
             "parameters.properties.x." + keyword),
            (#"{"type":"object","properties":{"x":{"type":"array","items":{"const":"x",""# + keyword + #"":"ignored"}}}}"#,
             "parameters.properties.x.items." + keyword),
            (#"{"type":"object","properties":{"x":{"anyOf":[{"type":"string",""# + keyword + #"":"ignored"}]}}}"#,
             "parameters.properties.x.anyOf[0]." + keyword),
            (#"{"type":"object","additionalProperties":{"type":"string",""# + keyword + #"":"ignored"}}"#,
             "parameters.additionalProperties." + keyword),
        ]
        for (source,path) in probes {
            do {
                _ = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:Data(source.utf8))
                throw InferenceError("SDK accepted unsupported original keyword",code:500)
            } catch let error as InferenceError where error.code == 400 {
                guard error.description == path else { throw error }
            }
        }
    }
    let invalid: [(String, String)] = [
        (#"{"type":"integer","const":"yes"}"#, "const"),
        (#"{"type":"integer","enum":["1"]}"#, "enum"),
        (#"{"type":"string","const":"a","enum":["b"]}"#, "const"),
        (#"{"type":"integer","minimum":-9223372036854775809}"#, "minimum"),
        (#"{"type":"number","minimum":1.000000000000000000001}"#, "minimum"),
        (#"{"type":"string","title":null}"#, "title"),
        (#"{"type":"string","title":7}"#, "title"),
        (#"{"type":"string","description":null}"#, "description"),
        (#"{"type":"string","description":7}"#, "description"),
        (#"{"type":"string","examples":null}"#, "examples"),
        (#"{"type":"string","examples":{"value":"a"}}"#, "examples"),
        (#"{"type":"number","minimum":null}"#, "minimum"),
        (#"{"type":"integer","maximum":null}"#, "maximum"),
        (#"{"type":"object","additionalProperties":null}"#, "additionalProperties"),
        (#"{"type":"object","required":null}"#, "required"),
        (#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a","a"]}"#, "required[1]"),
        (#"{"type":"array","items":null}"#, "items"),
        (#"{"type":"array","items":{"type":"integer","description":null}}"#, "items.description"),
        (#"{"anyOf":[{"type":"string","examples":null}]}"#, "anyOf[0].examples"),
        (#"{"type":"object","additionalProperties":{"type":"number","maximum":null}}"#, "additionalProperties.maximum"),
    ] + ["minItems", "maxItems"].flatMap { key in
        ["18446744073709551616", "2.0", "2e0", "-1", "-0.0", "null",
         "9007199254740992.0", "9007199254740992e0", "18446744073709551615.0",
         "1.8446744073709551615e19"].map { literal in
            (#"{"type":"array","items":{"type":"integer"},""# + key + #"":"# + literal + "}", key)
        }
    }
    for (rule, field) in invalid {
        let source = #"{"type":"object","additionalProperties":false,"properties":{"x":"# + rule + "}}"
        do {
            _ = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:Data(source.utf8))
            throw InferenceError("SDK received invalid inline schema",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "parameters.properties.x." + field else { throw error }
        }
    }

    let values = #"{"type":"object","additionalProperties":false,"properties":{"format":{"const":"ok"},"x":{"const":{"format":"literal","not":"literal"}}}}"#
    _ = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:Data(values.utf8))
    let lengthKeysAsData = #"{"type":"object","properties":{"x":{"const":{"minItems":9007199254740992.0,"maxItems":18446744073709551615e0}}}}"#
    _ = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:Data(lengthKeysAsData.utf8))

    let titleSource = Data(#"{"type":"object","additionalProperties":false,"properties":{"x":{"type":"string","title":"Text","description":"Free text"},"y":{"type":"string","title":"Choice","enum":["a","b"]},"z":{"type":"string","title":"Fixed","const":"yes"}}}"#.utf8)
    let titled = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:titleSource)
    var request = ChatRequest(input:[.message(.user,[.text("hi")])])
    let titledTool = Transcript.ToolDefinition(name:"read",description:"Read",parameters:titled)
    request.tools = [try KernstrideExecutor.tool(titledTool,originalSchema:nil)]
    let sdkWire = String(decoding:try request.encode(),as:UTF8.self)
    guard sdkWire.contains(#""description":"Free text""#), sdkWire.contains(#""enum":["a","b"]"#),
          sdkWire.contains(#""const":"yes""#)
    else { throw InferenceError("Titled string projection lost content") }
    request.tools = [try KernstrideExecutor.tool(titledTool,originalSchema:titleSource)]
    guard String(decoding:try request.encode(),as:UTF8.self).contains(#""title":"Text""#)
    else { throw InferenceError("Original title lost") }

    for (rule, sdkConstraint, originalConstraint) in [
        (#"{"minItems":2,"maxItems":2}"#, #""minItems":2"#, #""x":{"maxItems":2,"minItems":2}"#),
        (#"{"items":{"type":"integer"}}"#, #""items":{"type":"integer"}"#, #""x":{"items":{"type":"integer"}}"#),
    ] {
        let text = #"{"type":"object","additionalProperties":false,"properties":{"x":"# + rule + "}}"
        let source = Data(text.utf8)
        let sdk = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:source)
        let data = String(decoding:try JSONEncoder().encode(sdk),as:UTF8.self)
        guard data.contains(#""type":"array""#), data.contains(#""type":"string""#), data.contains(sdkConstraint)
        else { throw InferenceError("Untyped array projection lost value shapes") }
        let tool = Transcript.ToolDefinition(name:"read",description:"Read",parameters:sdk)
        request.tools = [try KernstrideExecutor.tool(tool,originalSchema:nil)]
        do {
            _ = try request.encode()
            throw InferenceError("Untyped array projection accepted without source",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description.contains("requires the original inline schema") else { throw error }
        }
        request.tools = [try KernstrideExecutor.tool(tool,originalSchema:source)]
        let wire = String(decoding:try request.encode(),as:UTF8.self)
        guard wire.contains(originalConstraint)
        else { throw InferenceError("Original untyped array constraint changed") }
    }
}

@available(macOS 27.2, *)
func untypedAndUnicodeToolSchemas() throws {
    let shapedRules = [
        "{}", #"{"title":"Label","description":"Value","default":null,"examples":[1]}"#,
        #"{"minimum":1,"maximum":9}"#,
        #"{"required":["a"]}"#, #"{"additionalProperties":false}"#,
        #"{"required":["a"],"additionalProperties":{"type":"integer"}}"#,
        #"{"properties":{"a":{}},"required":["a"],"additionalProperties":false}"#,
        #"{"type":"array","items":{"description":"Free text or another kind"}}"#,
        #"{"type":"object","additionalProperties":{"description":"Any value"}}"#,
        #"{"anyOf":[{"minimum":1},{"type":"string"}]}"#,
        #"{"anyOf":[{"description":"Any value"},{"type":"array"}]}"#,
        #"{"minimum":1,"items":{"type":"integer"},"additionalProperties":{"type":"string"}}"#,
    ]
    let objectWithDistinctKeys = #"{"type":"object","required":["café","café"],"properties":{"café":{"type":"integer"},"café":{"type":"string"}},"additionalProperties":false}"#
    let collidingRules = [objectWithDistinctKeys,
                          #"{"type":"array","items":"# + objectWithDistinctKeys + "}",
                          #"{"type":"object","additionalProperties":"# + objectWithDistinctKeys + "}",
                          #"{"anyOf":[{"type":"null"},"# + objectWithDistinctKeys + "]}"]
    let wrapped = (shapedRules + collidingRules).map {
        #"{"type":"object","additionalProperties":false,"properties":{"x":"# + $0 + "}}"
    }
    for json in wrapped + [objectWithDistinctKeys] {
        let original = Data(json.utf8)
        let sdk = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:original)
        let tool = Transcript.ToolDefinition(name:"read",description:"Read",parameters:sdk)
        var request = ChatRequest(input:[.message(.user,[.text("hi")])])
        request.tools = [try KernstrideExecutor.tool(tool,originalSchema:nil)]
        do {
            _ = try request.encode()
            throw InferenceError("Projected schema accepted without its original",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description.contains("requires the original inline schema") else { throw error }
        }

        request.tools = [try KernstrideExecutor.tool(tool,originalSchema:original)]
        let wire = try request.encode()
        if json.contains("café") {
            guard wire.range(of:Data(#""café":{"type":"integer"}"#.utf8)) != nil,
                  wire.range(of:Data("\"cafe\u{0301}\":{\"type\":\"string\"}".utf8)) != nil
            else { throw InferenceError("Original property keys were merged") }
        }
    }
}

@available(macOS 27.2, *)
func rootFoundationMaps() throws {
    let lossless = [
        #"{"type":"integer"}"#,
        #"{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false}"#,
        #"{"anyOf":[{"type":"integer"},{"type":"string"}]}"#,
        #"{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false}}"#,
        #"{"type":"object","additionalProperties":{"type":"object","properties":{},"additionalProperties":false}}"#,
    ]
    let lossy = [
        #"{"required":["n"],"additionalProperties":{"type":"integer"}}"#,
        #"{"additionalProperties":{"type":"integer","enum":[1,2]}}"#,
        #"{"additionalProperties":{"type":"boolean","const":true}}"#,
        #"{"additionalProperties":{"type":"number","minimum":9007199254740993}}"#,
        #"{"additionalProperties":{"minItems":1,"items":{"type":"integer"}}}"#,
        #"{"additionalProperties":{"type":"object","properties":{"café":{"type":"integer"},"café":{"type":"string"}},"additionalProperties":false}}"#,
    ]
    func definition(_ data: Data) throws -> Transcript.ToolDefinition {
        try .init(name:"read",description:"Read",parameters:KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:data))
    }
    func bridge(_ tool: FunctionTool) throws -> String {
        var request = ChatRequest(input:[.message(.user,[.text("hi")])])
        request.tools = [tool]
        return String(decoding:try request.encode(),as:UTF8.self)
    }
    for rule in lossless {
        let original = Data((#"{"type":"object","additionalProperties":"# + rule + "}").utf8)
        let tool = try definition(original)
        let wire = try bridge(KernstrideExecutor.tool(tool,originalSchema:nil))
        guard !wire.contains(#""$ref""#), !wire.contains(#""definitions""#),
              wire.contains(#""additionalProperties":{"#) else {
            throw InferenceError("Typed map definition table was not expanded")
        }
    }
    for rule in lossy {
        let original = Data((#"{"type":"object","# + rule.dropFirst()).utf8)
        let tool = try definition(original)
        do {
            _ = try bridge(KernstrideExecutor.tool(tool,originalSchema:nil))
            throw InferenceError("Typed map accepted without its original schema",code:500)
        } catch let e as InferenceError where e.code == 400 {
            guard e.description.contains("requires the original inline schema") else { throw e }
        }
        _ = try bridge(KernstrideExecutor.tool(tool,originalSchema:original))
    }
    let markerTitle = Data(#"{"type":"object","title":"KernstrideToolSchemaRequiresInline","properties":{"n":{"type":"integer"}},"additionalProperties":false}"#.utf8)
    let sourceWire = try bridge(KernstrideExecutor.tool(definition(markerTitle),originalSchema:markerTitle))
    guard sourceWire.contains(#""title":"KernstrideToolSchemaRequiresInline""#),
          !sourceWire.contains(#""inline_parameters""#) else {
        throw InferenceError("Bridge confused the original title with SDK metadata")
    }

    let mapWithTwoTables = ##"{"type":"object","additionalProperties":{"$ref":"#/$defs/a"},"$defs":{"a":{"type":"integer"}},"definitions":{"a":{"type":"string"}}}"##
    do {
        _ = try bridge(FunctionTool(name:"read",description:"Read",foundationSchema:mapWithTwoTables))
        throw InferenceError("Bridge accepted conflicting definition tables",code:500)
    } catch let e as InferenceError where e.code == 400 {
        guard e.description == "Conflicting Foundation schema definition tables" else { throw e }
    }
}

@available(macOS 27.2, *)
func composedFoundationSchemas() throws {
    typealias Object = [String:Any]
    func object(_ properties: Object, required: [String] = []) -> Object {
        ["type":"object","properties":properties,"required":required,"additionalProperties":false]
    }
    func projected(_ source: Object) throws -> GenerationSchema {
        try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:
            JSONSerialization.data(withJSONObject:source,options:.sortedKeys))
    }
    func encoded(_ schema: GenerationSchema) throws -> Object {
        guard let json = try JSONSerialization.jsonObject(with:JSONEncoder().encode(schema)) as? Object else {
            throw InferenceError("Expected encoded schema object")
        }
        return json
    }
    func encode(_ source: Object, original: Data? = nil) throws -> Object {
        let schema = try JSONDecoder().decode(GenerationSchema.self,from:
            JSONSerialization.data(withJSONObject:source))
        let tool = Transcript.ToolDefinition(name:"read",description:"Read",parameters:schema)
        var body = ChatRequest(input:[.message(.user,[.text("hi")])])
        body.tools = [try KernstrideExecutor.tool(tool,originalSchema:original)]
        guard let request = try JSONSerialization.jsonObject(with:body.encode()) as? Object,
              let tools = request["tools"] as? [Object], let params = tools.first?["parameters"] as? Object else {
            throw InferenceError("Missing native tool schema")
        }
        return params
    }

    let left = object(["a":["type":"integer"]],required:["a"])
    let right = object(["b":["type":"string"]],required:["b"])
    let leftSchema = try projected(left), rightSchema = try projected(right)
    guard try leftSchema.name == projected(left).name, leftSchema.name != rightSchema.name else {
        throw InferenceError("Independent schema definition names are unstable or collide")
    }
    let combined = try object(["left":encoded(leftSchema),"right":encoded(rightSchema)])
    let native = try encode(combined)
    guard let properties = native["properties"] as? [String:Object],
          let a = properties["left"]?["properties"] as? Object,
          let b = properties["right"]?["properties"] as? Object,
          Set(a.keys) == ["a"], Set(b.keys) == ["b"] else {
        throw InferenceError("Composed projection lost an independent definition")
    }

    let exact = object(["n":["type":"integer","enum":[1,2]]],required:["n"])
    let exactBytes = try JSONSerialization.data(withJSONObject:exact,options:.sortedKeys)
    var marked = try encoded(projected(exact))
    _ = try encode(marked,original:exactBytes)
    let enumSiblings: [(String, Any)] = [
        ("minimum",1), ("maximum",1), ("minItems",1), ("maxItems",1),
        ("items",["type":"integer"]), ("properties",["a":["type":"integer"]]),
        ("required",["a"]), ("additionalProperties",false),
        ("additionalProperties",["type":"integer"]),
    ]
    for (keyword, value) in enumSiblings {
        let original = object(["mode":["enum":["fast","slow"],keyword:value]],required:["mode"])
        let bytes = try JSONSerialization.data(withJSONObject:original,options:.sortedKeys)
        let native = try encode(encoded(projected(original)),original:bytes)
        guard try JSONSerialization.data(withJSONObject:native,options:.sortedKeys) == bytes else {
            throw InferenceError("Original string enum declaration changed during SDK pairing")
        }
    }
    let explicitConflict = object(["mode":["type":"integer","enum":["fast"]]],required:["mode"])
    do {
        _ = try projected(explicitConflict)
        throw InferenceError("Accepted a string enum with an incompatible explicit type",code:500)
    } catch let error as InferenceError where error.code == 400 {
        guard error.description == "parameters.properties.mode.enum" else { throw error }
    }
    let inactive = object([
        "n":["type":"integer","enum":[1,2],"items":["type":"integer"],"minItems":3],
        "label":["type":"string","minimum":3],
        "enabled":["type":"boolean","properties":["x":["type":"string"]],"required":["x"],
                   "additionalProperties":false],
    ],required:["n"])
    _ = try encode(encoded(projected(inactive)),original:JSONSerialization.data(withJSONObject:inactive,options:.sortedKeys))
    let rawProjection = try String(decoding:exactBytes,as:UTF8.self).withCString { input in
        guard let result = ks_foundation_unique_titles_json(input),
              let projection = try JSONSerialization.jsonObject(with:Data(String(cString:result).utf8)) as? Object else {
            throw InferenceError("Missing raw Foundation projection")
        }
        return projection
    }
    guard let projectedBranch = (rawProjection["anyOf"] as? [Object])?.first else {
        throw InferenceError("Missing projected branch")
    }
    func withBranch(_ branch: Object) -> Object {
        rawProjection.merging(["anyOf":[branch]]) { _, replacement in replacement }
    }
    func rejectChangedBranch(_ projection: Object, source: Data) throws {
        do {
            _ = try encode(projection,original:source)
            throw InferenceError("Modified Foundation branch accepted with its original source",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
        }
    }
    var annotated = projectedBranch
    annotated["description"] = "Display annotation"
    _ = try encode(withBranch(annotated),original:exactBytes)
    let wrongType = object(["n":["type":"string"]],required:["n"])
    let changedBranches = [
        wrongType,
        object(["n":["type":"integer","minimum":2]],required:["n"]),
        object(["n":["type":"integer"],"other":["type":"string"]],required:["n","other"]),
        object(["n":["type":"integer"]]),
        object([:]),
    ]
    for branch in changedBranches {
        var replacement = branch
        replacement["title"] = projectedBranch["title"]
        try rejectChangedBranch(withBranch(replacement),source:exactBytes)
    }
    let stale = try JSONSerialization.data(withJSONObject:
        object(["n":["type":"integer","enum":[3]]],required:["n"]),options:.sortedKeys)
    for source in [stale, exactBytes + Data(" ".utf8)] {
        do {
            _ = try encode(marked,original:source)
            throw InferenceError("Mismatched Foundation projection source accepted",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
        }
    }
    let definitions = marked.removeValue(forKey:"$defs")
    let oldChild = object(["n":["type":"integer","enum":[3]]],required:["n"])
    let forms: [(Object) -> Object] = [
        { $0 },
        { ["type":"array","items":$0] },
        { ["type":"object","additionalProperties":$0] },
        { ["title":"Choice","anyOf":[$0,["type":"null"]]] },
    ]
    for wrap in forms {
        var outer = object(["x":wrap(marked)])
        outer["$defs"] = definitions
        do {
            _ = try encode(outer)
            throw InferenceError("Nested projection accepted without its original schema",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description.contains("requires the original inline schema") else { throw error }
        }
        let original = try JSONSerialization.data(withJSONObject:object(["x":wrap(exact)]),options:.prettyPrinted)
        _ = try encode(outer,original:original)
        var replacement = wrongType
        replacement["title"] = projectedBranch["title"]
        try rejectChangedBranch(object(["x":wrap(withBranch(replacement))]),source:original)
        for fields in [["x":wrap(oldChild)], ["missing":wrap(exact)]] {
            let invalid = try JSONSerialization.data(withJSONObject:object(fields))
            do {
                _ = try encode(outer,original:invalid)
                throw InferenceError("Nested projection accepted a stale or missing source",code:500)
            } catch let error as InferenceError where error.code == 400 {
                guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
            }
        }
    }

    func verifyComposition(_ projection: Object, _ matching: Object, _ changed: [Object]) throws {
        var schema = projection
        schema["$defs"] = definitions
        _ = try encode(schema,original:JSONSerialization.data(withJSONObject:matching))
        for different in changed {
            do {
                _ = try encode(schema,original:JSONSerialization.data(withJSONObject:different))
                throw InferenceError("Composition accepted mismatched unmarked constraints",code:500)
            } catch let error as InferenceError where error.code == 400 {
                guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
            }
        }
    }
    let mode: Object = ["type":"string","enum":["fresh","steady"]]
    var equivalentMode: Object = ["enum":["steady","fresh"],"description":"Business mode"]
    var open = object(["x":exact,"mode":mode],required:["x","mode"])
    open["additionalProperties"] = true
    try verifyComposition(object(["x":marked,"mode":mode],required:["x","mode"]),
                          object(["x":exact,"mode":equivalentMode],required:["mode","x"]),
                          [object(["x":exact,"mode":mode],required:["x"]),open,
                           object(["x":exact,"mode":["type":"string","enum":["stale"]]],required:["x","mode"]),
                           object(["x":exact,"mode":["type":"integer"]],required:["x","mode"]),
                           object(["x":exact],required:["x"]),
                           object(["x":exact,"mode":mode,"extra":["type":"string"]],required:["x","mode"])])
    let bounded: Object = ["type":"number","minimum":0,"maximum":1.25]
    try verifyComposition(object(["x":marked,"n":bounded]),object(["x":exact,"n":bounded]),
                          [object(["x":exact,"n":["type":"number","minimum":-1,"maximum":2]])])
    func array(_ items: Object, _ low: Int, _ high: Int) -> Object {
        object(["x":["type":"array","items":items,"minItems":low,"maxItems":high]])
    }
    try verifyComposition(array(marked,1,2),array(exact,1,2),[array(exact,0,2),array(exact,1,3)])
    func alternative(_ branch: Object, _ other: Object) -> Object {
        object(["x":["title":"Choice","anyOf":[branch,other]]])
    }
    equivalentMode["type"] = "string"
    try verifyComposition(alternative(marked,mode),alternative(exact,equivalentMode),
                          [alternative(exact,["type":"string","const":"stale"]),
                           object(["x":["anyOf":[exact,mode,["type":"null"]]]])])

    var opened = object(["x":mode],required:["x"])
    opened["additionalProperties"] = true
    let lossless: [(Object, [Object])] = [
        (object(["x":mode],required:["x"]),
         [object(["x":mode]),opened,
          object(["x":["type":"string","enum":["stale"]]],required:["x"]),
          object(["x":["type":"integer"]],required:["x"])]),
        (object(["x":["type":"array","items":["type":"integer"],"minItems":1,"maxItems":2]]),
         [object(["x":["type":"array","items":["type":"integer"],"minItems":0,"maxItems":3]])]),
        (object(["x":bounded]),[object(["x":["type":"number","maximum":2]])]),
        (["type":"object","additionalProperties":["type":"integer"]],
         [["type":"object","additionalProperties":["type":"string"]]])
    ]
    for (original, changed) in lossless {
        let projection = try encoded(projected(original))
        _ = try encode(projection,original:JSONSerialization.data(withJSONObject:original))
        for different in changed {
            do {
                _ = try encode(projection,original:JSONSerialization.data(withJSONObject:different))
                throw InferenceError("Lossless projection accepted stale assertions",code:500)
            } catch let error as InferenceError where error.code == 400 {
                guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
            }
        }
    }

    // Some SDK encodings discard reference siblings. Exercise the C bridge
    // with siblings still present, as a client can supply the SDK JSON directly.
    let markedRoot = try encoded(projected(exact))
    let name = markedRoot["title"] as! String
    let target = markedRoot.filter { $0.key != "$defs" }
    var table = (markedRoot["$defs"] as? Object) ?? [:]
    table[name] = target
    let placements: [(Object) -> Object] = [{ $0 }] + forms.map { wrap in { object(["x":wrap($0)]) } }
    for (index, wrap) in placements.enumerated() {
        let source = index == 0 ? exactBytes : try JSONSerialization.data(withJSONObject:wrap(exact))
        func bridgeReference(_ assertions: Object) throws {
            var ref = assertions
            ref["$ref"] = "#/$defs/" + name
            var sdk = wrap(ref)
            sdk["$defs"] = table
            let wire = try JSONSerialization.data(withJSONObject:sdk)
            var body = ChatRequest(input:[.message(.user,[.text("hi")])])
            body.tools = [FunctionTool(name:"read",description:"Read",foundationSchema:String(decoding:source,as:UTF8.self),
                                       original:true,projection:String(decoding:wire,as:UTF8.self))]
            _ = try body.encode()
        }
        try bridgeReference(["additionalProperties":false,"description":"Reference annotation"])
        for changed: Object in [["required":["n","other"]], ["additionalProperties":true], ["const":["n":1]]] {
            do {
                try bridgeReference(changed)
                throw InferenceError("Bound reference accepted stale sibling assertions",code:500)
            } catch let error as InferenceError where error.code == 400 {
                guard error.description == "Original inline schema does not match Foundation projection" else { throw error }
            }
        }
    }

    var ordinary = object(["x":["type":"integer"]])
    ordinary["title"] = "KernstrideToolSchemaRequiresInline"
    guard try encode(ordinary)["title"] as? String == ordinary["title"] as? String else {
        throw InferenceError("Ordinary SDK title treated as an internal marker")
    }
    ordinary["title"] = marked["title"]
    _ = try encode(ordinary)
    ordinary["title"] = "OrdinaryDescription"
    ordinary["description"] = marked["description"]
    _ = try encode(ordinary)
    _ = try encode(object(["x":["const":"KernstrideToolSchemaRequiresInline"]]))
}

@available(macOS 27.2, *)
private struct RootToolTestModel: LanguageModel {
    typealias Executor = RootToolTestExecutor
    let executorConfiguration = UUID()
    let capabilities = LanguageModelCapabilities([.toolCalling])
    let ledger: KernstrideToolLedger?
    let arguments: String
    let history = ToolHistory()

    init(ledger: KernstrideToolLedger?, arguments: String = #"{"x":4}"#) {
        self.ledger = ledger
        self.arguments = arguments
    }
}

@available(macOS 27.2, *)
private struct RootToolTestExecutor: LanguageModelExecutor {
    typealias Configuration = UUID
    typealias Model = RootToolTestModel
    init(configuration: UUID) throws {}
    func respond(to request: LanguageModelExecutorGenerationRequest, model: Model,
                 streamingInto channel: LanguageModelExecutorGenerationChannel) async throws {
        var replayed = false
        for entry in request.transcript {
            if model.ledger == nil, case .toolCalls(let calls) = entry {
                for call in calls {
                    let replay = try await model.history.replay(id:call.id,name:call.toolName,
                                                                arguments:call.arguments.jsonString)
                    guard try replay.utf8.elementsEqual(ToolHistory.arguments(model.arguments).utf8) else {
                        throw InferenceError("Non-ledger history changed the delivered parameters")
                    }
                    replayed = true
                }
            }
            if case .toolOutput(let output) = entry {
                guard model.ledger != nil || replayed else { throw InferenceError("Tool history was not replayed") }
                if let ledger = model.ledger {
                    _ = try await KernstrideExecutor.renderHistory(request.transcript,ledger:ledger,toolHistory:model.history)
                }
                for part in output.segments {
                    if case .text(let text) = part {
                        await channel.send(.response(entryID:request.id.uuidString,
                            action:.appendText(text.content,segmentID:"result",tokenCount:1)))
                        return
                    }
                }
            }
        }
        let id = UUID().uuidString
        let payload: String
        if let ledger = model.ledger {
            payload = try await ledger.authorize(callID:id,name:"readTaskStatus",arguments:model.arguments)
        } else {
            payload = model.arguments
            try await model.history.remember([.init(id:id,name:"readTaskStatus",arguments:payload)])
        }
        await channel.send(.toolCalls(entryID:request.id.uuidString,action:.toolCall(id:id,name:"readTaskStatus",
            action:.appendArguments(payload,tokenCount:1))))
    }
}

@available(macOS 27.2, *)
private struct PlainRootTool: Tool {
    let name = "readTaskStatus"
    let description = "Read"
    let parameters: GenerationSchema

    func call(arguments: GeneratedContent) async throws -> String {
        try ToolHistory.arguments(arguments.jsonString)
    }
}

@available(macOS 27.2, *)
func ordinaryToolCredentialName() async throws {
    let key = KernstrideToolLedger.field
    let schema: [String:Any] = ["type":"object","required":[key],"additionalProperties":false,
                              "properties":[key:["type":"integer"],"details":["type":"object",
                                "properties":[key:["type":"string"]],"additionalProperties":false]]]
    let original = try JSONSerialization.data(withJSONObject:schema)
    let sdk = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:original)
    let definition = Transcript.ToolDefinition(name:"readTaskStatus",description:"Read",parameters:sdk)
    for source in [nil,original] {
        var request = ChatRequest(input:[.message(.user,[.text("hi")])])
        request.tools = [try KernstrideExecutor.tool(definition,originalSchema:source)]
        guard let wire = try JSONSerialization.jsonObject(with:request.encode()) as? [String:Any],
              let tools = wire["tools"] as? [[String:Any]], let parameters = tools.first?["parameters"] as? [String:Any],
              let fields = parameters["properties"] as? [String:[String:Any]],
              fields[key]?["type"] as? String == "integer", parameters["required"] as? [String] == [key] else {
            throw InferenceError("Ordinary declaration lost its credential-shaped field")
        }
        request.foundationUsesLedger = true
        do {
            _ = try request.encode()
            throw InferenceError("Ledger declaration accepted a reserved field",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Tool schema collision" else { throw error }
        }
    }
    let values = "{\"\(key)\":4,\"details\":{\"\(key)\":\"data\"}}"
    let model = RootToolTestModel(ledger:nil,arguments:values)
    let session = LanguageModelSession(model:model,tools:[PlainRootTool(parameters:sdk)])
    let response = try await session.respond(to:"Read the supplied fields.")
    guard try response.content.utf8.elementsEqual(ToolHistory.arguments(values).utf8) else {
        throw InferenceError("SDK delivery changed an ordinary credential-shaped field")
    }
}

@available(macOS 27.2, *)
func rootToolCredentialHandoff(_ ledger: KernstrideToolLedger) async throws {
    for schema in [
        #"{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}"#,
        #"{"type":"object","additionalProperties":{"type":"integer"}}"#,
        #"{"type":"object","anyOf":[{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"],"additionalProperties":false}]}"#,
        #"{"type":"object","enum":[{"x":4},{"y":"other"}]}"#,
    ] {
        let data = Data(schema.utf8)
        let parameters = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:data)
        let tool = try KernstrideTool(name:"readTaskStatus",target:"tasks/v1",description:"Read",
                                      schema:parameters,ledger:ledger) { invocation in
            String(decoding:invocation.arguments,as:UTF8.self)
        }
        let declared = String(decoding:try JSONEncoder().encode(tool.parameters),as:UTF8.self)
        guard !declared.contains(KernstrideToolLedger.field) else {
            throw InferenceError("Ledger credential appeared in the SDK declaration")
        }
        let session = LanguageModelSession(model:RootToolTestModel(ledger:ledger),tools:[tool])
        let response = try await session.respond(to:"Read x.")
        guard response.content == #"{"x":4}"# else { throw InferenceError("Credential handoff lost root tool parameters") }
    }

    let key = KernstrideToolLedger.field
    let reserved: [String:Any] = ["type":"object","title":"Reserved","properties":[key:["type":"string"]],
                                  "required":[key],"additionalProperties":false]
    let control: [String:Any] = ["type":"object","title":"Status","properties":["x":["type":"integer"]],
                                 "required":["x"],"additionalProperties":false]
    let branch: [String:Any] = ["anyOf":[control,reserved],"title":"RootChoice"]
    let nestedBranch: [String:Any] = ["anyOf":[["anyOf":[control,reserved],"title":"Branch"]],"title":"OuterChoice"]
    let rootReference: [String:Any] = ["anyOf":[["$ref":"#/$defs/Reserved"]],"title":"RootReference","$defs":["Reserved":reserved]]
    for invalid in [reserved,branch,nestedBranch,rootReference] {
        let data = try JSONSerialization.data(withJSONObject:invalid)
        let schema = try JSONDecoder().decode(GenerationSchema.self,from:data)
        do {
            _ = try KernstrideTool(name:"readTaskStatus",target:"tasks/v1",description:"Read",
                                   schema:schema,ledger:ledger) { _ in "unused" }
            throw InferenceError("Reserved root credential accepted",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Tool schema collision" else { throw error }
        }
    }
    let other: [String:Any] = ["type":"object","properties":["y":["type":"string"]],"additionalProperties":false]
    let unnamed = [control.filter { $0.key != "title" },other]
    let ambiguous = try JSONDecoder().decode(GenerationSchema.self,from:
        JSONSerialization.data(withJSONObject:["title":"Choice","anyOf":unnamed]))
    do {
        _ = try KernstrideTool(name:"readTaskStatus",target:"tasks/v1",description:"Read",
                               schema:ambiguous,ledger:ledger) { _ in "unused" }
        throw InferenceError("Ambiguous inferred branch declaration accepted",code:500)
    } catch let error as InferenceError where error.code == 400 {
        guard error.description == "Colliding Foundation schema paths require an inline tool schema" else { throw error }
    }

    let nested: [String:Any] = ["type":"object","properties":["x":reserved],"additionalProperties":false]
    let nestedData = try JSONSerialization.data(withJSONObject:nested)
    let schema = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:nestedData)
    let wrapper = try KernstrideTool(name:"readTaskStatus",target:"tasks/v1",description:"Read",
                                     schema:schema,ledger:ledger) { _ in "unused" }
    let definition = Transcript.ToolDefinition(name:wrapper.name,description:wrapper.description,parameters:wrapper.parameters)
    var request = ChatRequest(input:[.message(.user,[.text("hi")])])
    request.foundationUsesLedger = true
    request.tools = [try KernstrideExecutor.tool(definition,originalSchema:nil)]
    guard let wire = try JSONSerialization.jsonObject(with:request.encode()) as? [String:Any],
          let tools = wire["tools"] as? [[String:Any]],
          let parameters = tools.first?["parameters"] as? [String:Any],
          let fields = parameters["properties"] as? [String:[String:Any]], fields[key] == nil,
          let nestedFields = fields["x"]?["properties"] as? [String:Any], nestedFields[key] != nil else {
        throw InferenceError("Nested credential-shaped parameter was removed")
    }

    let dynamicRequired: [String:Any] = ["type":"object","required":[key],"additionalProperties":["type":"string"]]
    for invalid in [reserved,dynamicRequired] {
        let invalidOriginal = try JSONSerialization.data(withJSONObject:["type":"object","anyOf":[control,invalid]])
        request.tools = [try KernstrideExecutor.tool(definition,originalSchema:invalidOriginal)]
        do {
            _ = try request.encode()
            throw InferenceError("Original schema introduced a reserved root field",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == "Tool schema collision" else { throw error }
        }
    }

    let literal = [key:"business text"]
    for assertion in [["const":literal], ["enum":[["other":"ok"],literal]]] as [[String:Any]] {
        var finite: [String:Any] = ["type":"object","properties":[String:Any]()]
        finite.merge(assertion) { _, value in value }
        for original in [finite, ["type":"object","anyOf":[control,finite]]] {
            let data = try JSONSerialization.data(withJSONObject:original,options:.sortedKeys)
            let projected = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:data)
            let tool = Transcript.ToolDefinition(name:wrapper.name,description:wrapper.description,parameters:projected)
            request.tools = [try KernstrideExecutor.tool(tool,originalSchema:data)]
            request.foundationUsesLedger = false
            _ = try request.encode()
            request.foundationUsesLedger = true
            do {
                _ = try request.encode()
                throw InferenceError("Root finite schema accepted a credential field",code:500)
            } catch let error as InferenceError where error.code == 400 {
                guard error.description == "Tool schema collision" else { throw error }
            }
        }
        let data = try JSONSerialization.data(withJSONObject:
            ["type":"object","properties":["x":finite],"required":["x"],"additionalProperties":false],options:.sortedKeys)
        let projected = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:data)
        let tool = Transcript.ToolDefinition(name:wrapper.name,description:wrapper.description,parameters:projected)
        request.tools = [try KernstrideExecutor.tool(tool,originalSchema:data)]
        _ = try request.encode()
    }
}

@available(macOS 27.2, *)
func ledgerHistoryReceipts(_ ledger: KernstrideToolLedger) async throws {
    let name = "readTaskStatus", target = "tasks/v1", history = ToolHistory()
    let first = "receipt-first", second = "receipt-second"
    let numbers = #"{"n":18446744073709551615}"#
    let firstPayload = try await ledger.authorize(callID:first,name:name,arguments:numbers)
    let secondPayload = try await ledger.authorize(callID:second,name:name,arguments:"{}")
    let firstCall = Transcript.ToolCall(id:first,toolName:name,arguments:try GeneratedContent(json:firstPayload))
    let secondCall = Transcript.ToolCall(id:second,toolName:name,arguments:try GeneratedContent(json:secondPayload))
    func result(_ id: String, _ text: [String], toolName: String = "readTaskStatus") -> Transcript.Entry {
        .toolOutput(.init(id:id,toolName:toolName,segments:text.map { .text(.init(content:$0)) }))
    }
    func expectRejection(_ entries: [Transcript.Entry], _ expected: String, ledger: KernstrideToolLedger?) async throws {
        do {
            _ = try await KernstrideExecutor.renderHistory(Transcript(entries:entries),ledger:ledger,toolHistory:history)
            throw InferenceError("Invalid tool history accepted",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == expected else { throw error }
        }
    }

    let firstGroup: Transcript.Entry = .toolCalls(.init([firstCall]))
    let completedResult = "café\r\nready <|image_pad|>"
    let claimed = result(first,["café\r\n","ready <|image_","pad|>"])
    let incomplete = "Tool history requires a completed ledger call"
    try await expectRejection([firstGroup,claimed],incomplete,ledger:ledger)
    do {
        _ = try await ledger.dispatch(name:name,target:target,arguments:firstPayload) { _ in
            throw InferenceError("No fixture receipt")
        }
    } catch let error as InferenceError where error.description == "No fixture receipt" {}
    try await expectRejection([firstGroup,claimed],incomplete,ledger:ledger)
    _ = try await ledger.reconcile(callID:first) { _ in .completed(completedResult) }
    _ = try await ledger.dispatch(name:name,target:target,arguments:secondPayload) { _ in "" }

    for changed in ["other", "cafe\u{0301}\r\nready <|image_pad|>", "café\nready <|image_pad|>"] {
        try await expectRejection([firstGroup,result(first,[changed])],
                                  "Tool history output does not match the ledger receipt",ledger:ledger)
    }
    let mismatch = "Tool history output does not match its call"
    try await expectRejection([firstGroup,result(first,[completedResult],toolName:"other")],mismatch,ledger:ledger)
    try await expectRejection([firstGroup,claimed,claimed],mismatch,ledger:ledger)
    let ordinary = Transcript.ToolCall(id:first,toolName:name,arguments:try GeneratedContent(json:"{}"))
    try await expectRejection([.toolCalls(.init([ordinary])),result(first,[],toolName:"other")],mismatch,ledger:nil)

    let transcript = Transcript(entries:[.toolCalls(.init([firstCall,secondCall])),result(second,[]),claimed])
    let rendered = try await KernstrideExecutor.renderHistory(transcript,ledger:ledger,toolHistory:history)
    guard rendered.historyIDs == [first,second], rendered.input.count == 4,
          case .callJSON(let id, _, let arguments) = rendered.input[0], id == first, arguments == numbers,
          case .result(let secondID, let secondResult) = rendered.input[2], secondID == second, secondResult.isEmpty,
          case .result(let firstID, let firstResult) = rendered.input[3], firstID == first,
          firstResult.utf8.elementsEqual(completedResult.utf8) else {
        throw InferenceError("Invalid rendering of exact receipts or out-of-order results")
    }
}

@available(macOS 27.2, *)
func ledgerSessionRegistration(_ runtime: KernstrideRuntime) async throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:directory) }
    let id = UUID(), name = "readTaskStatus", target = "tasks/v1"
    let ledger = try KernstrideToolLedger(session:id,directory:directory,targets:[name:target])
    let other = try KernstrideToolLedger(session:id,directory:directory.appendingPathComponent("other"),targets:[name:target])
    let schema = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:
        Data(#"{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false}"#.utf8))
    let tool = try KernstrideTool(name:name,target:target,description:"Read",schema:schema,ledger:ledger) { _ in "OK" }
    let foreign = try KernstrideTool(name:name,target:target,description:"Read",schema:schema,ledger:other) { _ in "OK" }
    let ordinary = PlainRootTool(parameters:schema)
    let model = try KernstrideLanguageModel(runtime:runtime,session:id,ledger:ledger)
    _ = try model.makeSession(tools:[tool],instructions:Instructions("Read."))
    _ = try model.makeSession(tools:[tool],transcript:Transcript())
    for tools: [any Tool] in [[ordinary],[foreign],[tool,tool]] {
        do {
            _ = try model.makeSession(tools:tools)
            throw InferenceError("Invalid ledger tool registration accepted",code:500)
        } catch let error as InferenceError where error.code == 400 {}
    }

    // Executor requests expose definitions alone. The public model has no binding
    // until it is registered with its actual tools through makeSession.
    let request = LanguageModelExecutorGenerationRequest(
        id:UUID(),transcript:Transcript(),enabledTools:[.init(tool:tool)],
        generationOptions:.init(),contextOptions:.init(),metadata:[:])
    do {
        let executor = try KernstrideExecutor(configuration:model.executorConfiguration)
        _ = try await executor.render(request,model:model)
        throw InferenceError("Unbound ledger model accepted a definition",code:500)
    } catch let error as InferenceError where error.code == 400 {
        guard error.description.contains("makeSession") else { throw error }
    }
}

@available(macOS 27.2, *)
func exactLedgerBinding() async throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:directory) }
    let session = UUID(), request = UUID(), name = "read", callID = "call_binding"
    let target = "resource/é", otherTarget = "resource/e\u{301}"
    let scope = "scope/é", otherScope = "scope/e\u{301}"
    let ledger = try KernstrideToolLedger(session:session,directory:directory,targets:[name:target])
    let schema = try KernstrideLanguageModel.foundationToolSchema(
        fromInlineJSON:Data(#"{"type":"object","additionalProperties":false}"#.utf8))
    func rejects(_ reason: String, _ operation: () async throws -> Void) async throws {
        do {
            try await operation()
            throw InferenceError("Accepted a different ledger binding",code:500)
        } catch let error as InferenceError where error.code == 400 {
            guard error.description == reason else { throw error }
        }
    }

    try await ledger.start(request:request,scope:scope)
    let payload = try await ledger.authorize(callID:callID,name:name,arguments:"{}")
    let generated = try GeneratedContent(json:payload)
    try await rejects("Tool target mismatch") {
        _ = try KernstrideTool(name:name,target:otherTarget,description:"Read",schema:schema,ledger:ledger) { _ in "unexpected" }
    }
    try await rejects("Invalid tool credential") {
        _ = try await ledger.dispatch(name:name,target:otherTarget,arguments:payload) { _ in "unexpected" }
    }

    let fields = try KernstrideToolLedger.arguments(Data(payload.utf8))
    guard let key = fields[KernstrideToolLedger.field] as? String else { throw InferenceError("Missing test credential") }
    let path = directory.appendingPathComponent(session.uuidString).appendingPathComponent(key + ".json")
    let original = try Data(contentsOf:path)
    let record = try KernstrideToolLedger.arguments(original)
    guard let binding = record["invocation"] as? [String:Any] else { throw InferenceError("Missing test binding") }
    for (field, replacement) in [("scope",otherScope),("target",otherTarget)] {
        var changed = record
        changed["invocation"] = binding.merging([field:replacement]) { _, replacement in replacement }
        try JSONSerialization.data(withJSONObject:changed).write(to:path,options:.atomic)
        try await rejects("Changed tool binding") {
            _ = try await ledger.dispatch(name:name,target:target,arguments:payload) { _ in "unexpected" }
        }
    }
    try original.write(to:path,options:.atomic)
    guard try await ledger.dispatch(name:name,target:target,arguments:payload,operation:{ _ in "receipt" }) == "receipt"
    else { throw InferenceError("Original tool binding failed to dispatch") }
    try await ledger.finish(request:request)

    for (registeredTarget, requestedScope) in [(otherTarget,scope),(target,otherScope)] {
        let reopened = try KernstrideToolLedger(session:session,directory:directory,targets:[name:registeredTarget])
        try await rejects("Tool request binding conflict") { try await reopened.start(request:request,scope:requestedScope) }
    }
    let other = try KernstrideToolLedger(session:session,directory:directory,targets:[name:otherTarget])
    try await rejects("Tool binding mismatch") {
        _ = try await other.historyCall(name:name,callID:callID,generated:generated.jsonString)
    }
    try await ledger.start(request:request,scope:scope)
    try await rejects("Invalid tool credential") {
        _ = try await ledger.resume(callID:callID,target:otherTarget) { _ in "unexpected" }
    }
    guard try await ledger.resume(callID:callID,target:target,operation:{ _ in "unexpected" }) == "receipt",
          try await ledger.historyCall(name:name,callID:callID,generated:generated.jsonString).result == "receipt"
    else { throw InferenceError("Exact ledger binding failed to recover") }
    try await ledger.finish(request:request)
}

@available(macOS 27.2, *)
func historyCleanupAtTerminal(_ runtime: KernstrideRuntime) async throws {
    let model = try KernstrideLanguageModel(runtime:runtime,inlineToolSchemas:["invalid":Data([0xff])])
    let executor = try KernstrideExecutor(configuration:model.executorConfiguration)
    let otherSession = try KernstrideExecutor(configuration:model.executorConfiguration)
    let exact = #"{"count":42.0}"#
    let framework = try GeneratedContent(json:exact).jsonString
    try await executor.toolHistory.remember([.init(id:"exact",name:"read",arguments:exact)])
    let schema = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:
        Data(#"{"type":"object","properties":{},"additionalProperties":false}"#.utf8))
    let malformed = Transcript.ToolDefinition(name:"invalid",description:"Invalid inline schema",parameters:schema)
    let transcript = Transcript(entries:[.prompt(.init(segments:[.text(.init(content:"Reply only with OK."))]))])
    func request(_ max: Int, _ tools: [Transcript.ToolDefinition] = []) -> LanguageModelExecutorGenerationRequest {
        .init(id:UUID(),transcript:transcript,enabledTools:tools,
              generationOptions:.init(maximumResponseTokens:max),contextOptions:.init(),metadata:[:])
    }
    func retained() async throws {
        let replay = try await executor.toolHistory.replay(id:"exact",name:"read",arguments:framework)
        guard replay.utf8.elementsEqual(exact.utf8) else { throw InferenceError("Lost exact tool history") }
    }
    func respond(_ limit: Int, with session: KernstrideExecutor) async throws {
        let channel = LanguageModelExecutorGenerationChannel()
        let reader = Task {
            for try await _ in channel {}
        }
        defer { reader.cancel() }
        try await session.respond(to:request(limit),model:model,streamingInto:channel)
    }
    do {
        try await executor.respond(to:request(8,[malformed]),model:model,streamingInto:.init())
        throw InferenceError("Invalid inline tool schema accepted")
    } catch let e as InferenceError where e.description == "Invalid inline tool schema" {}
    try await retained()

    let cancelledRequest = request(8)
    let cancelled = Task {
        withUnsafeCurrentTask { $0?.cancel() }
        try await executor.respond(to:cancelledRequest,model:model,streamingInto:.init())
    }
    do {
        try await cancelled.value
        throw InferenceError("Cancelled executor request succeeded")
    } catch is CancellationError {}
    try await retained()

    try await respond(1,with:executor)
    try await retained()
    try await respond(48,with:otherSession)
    try await retained()
    do {
        _ = try await executor.toolHistory.replay(id:"exact",name:"read",arguments:#"{"count":1}"#)
        throw InferenceError("Another session cleared tool history validation",code:500)
    } catch let error as InferenceError where error.description == "Modified tool history arguments" {}
    try await respond(48,with:executor)
    let pruned = try await executor.toolHistory.replay(id:"exact",name:"read",arguments:#"{"count":1}"#)
    guard pruned == #"{"count":1}"# else { throw InferenceError("Obsolete history survived completion") }
}

private func toolResultRequestBodyLimit() throws {
    let schema = try KernstrideLanguageModel.foundationToolSchema(
        fromInlineJSON: Data(#"{"type":"object","properties":{},"additionalProperties":false}"#.utf8))
    let sdk = FunctionTool(name:"read",description:"Read",
                           foundationSchema:String(decoding:try JSONEncoder().encode(schema),as:UTF8.self))
    let limit = 32 * 1024 * 1024
    for tools: [FunctionTool] in [[], [sdk]] {
        func encode(_ output: String) throws -> Data {
            var request = ChatRequest(input:[.call(id:"a",name:"read",arguments:[:]), .result(id:"a",output:output)])
            request.tools = tools
            return try request.encode()
        }
        let empty = try encode("").count
        let text = String(repeating:"é",count:(limit - empty) / 2)
        let exact = text + ((limit - empty).isMultiple(of:2) ? "" : "a")
        guard try encode(exact).count == limit else { throw InferenceError("Exact request byte limit") }
        do {
            _ = try encode(exact + "a")
            throw InferenceError("Oversized request accepted")
        } catch let error as InferenceError where error.code == 413 && error.description == "body" {
        }
        if !tools.isEmpty {
            do {
                _ = try encode(String(repeating:"\"",count:limit + 1))
                throw InferenceError("Oversized Foundation result accepted")
            } catch let error as InferenceError where error.code == 413 && error.description == "body" {
                // Escapes make the SDK envelope exceed the generic JSON byte limit as well.
            }
        }
    }
}

private func foundationProjectionEnvelopeLimit() throws {
    let count = 4 * 1024 * 1024
    let description = String(repeating:"\"",count:count)
    let source = try JSONSerialization.data(withJSONObject:[
        "type":"object","additionalProperties":false,"description":description,
    ],options:.sortedKeys)
    let schema = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:source)
    var request = ChatRequest(input:[.message(.user,[.text("Read.")])])
    request.tools = try ["left","right"].map { name in
        try KernstrideExecutor.tool(.init(name:name,description:"Read",parameters:schema),originalSchema:source)
    }
    let native = try request.encode()
    guard native.count <= ks_request_body_limit(),
          let body = try JSONSerialization.jsonObject(with:native) as? [String:Any],
          let tools = body["tools"] as? [[String:Any]], tools.count == 2,
          tools.allSatisfy({ ($0["parameters"] as? [String:Any])?["description"] as? String == description })
    else { throw InferenceError("Foundation wrapper changed the effective request") }

    // Whitespace is part of the original declaration's bytes, not its native body.
    let padded = #"{"type":"object","additionalProperties":false}"# + String(repeating:" ",count:64 * 1024 * 1024)
    _ = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:Data(padded.utf8))
    guard ks_foundation_check_tool_field(padded,KernstrideToolLedger.field) == 1 else { throw InferenceError.current() }
    for original in [false,true] {
        request.tools = [.init(name:"read",description:"Read",foundationSchema:padded,original:original)]
        guard try request.encode().count < 1024 else { throw InferenceError("SDK JSON whitespace survived expansion") }
    }

    let nested = "{\"input\":" + String(repeating:"[",count:65) + "0" + String(repeating:"]",count:65) + "}"
    guard ks_foundation_request_json(nested,nil) == nil, ks_error_code() == 400,
          String(cString:ks_error_message()) == "Invalid JSON"
    else { throw InferenceError("Foundation JSON structural limit changed") }

    let nestedArray = String(repeating:#"{"type":"array","items":"#,count:40)
        + #"{"type":"string"}"# + String(repeating:"}",count:40)
    let deepSource = Data((#"{"type":"object","additionalProperties":false,"properties":{"x":"#
                           + nestedArray + "}}").utf8)
    let deepSchema = try KernstrideLanguageModel.foundationToolSchema(fromInlineJSON:deepSource)
    request.tools = [try KernstrideExecutor.tool(.init(name:"read",description:"Read",parameters:deepSchema),
                                                originalSchema:deepSource)]
    let expected = try JSONSerialization.jsonObject(with:deepSource)
    guard let deepRequest = try JSONSerialization.jsonObject(with:request.encode()) as? [String:Any],
          let deepTools = deepRequest["tools"] as? [[String:Any]], let parameters = deepTools.first?["parameters"],
          try JSONSerialization.data(withJSONObject:parameters,options:.sortedKeys) ==
              JSONSerialization.data(withJSONObject:expected,options:.sortedKeys) else {
        throw InferenceError("Deep Foundation tool schema changed during projection")
    }
}

@main
struct LocalInferenceAudit {
    static func main() async throws {
        try ChatEvents.mutations()
        try await exactToolHistoryAndSchema()
        try foundationDefinitionNames()
        try foundationProjectionWireShapes()
        try foundationRequestEnvelope()
        var noArguments = ChatRequest(input:[.message(.user,[.text("Call ping.")])])
        noArguments.tools = [.init(name:"ping",description:"Check availability",parameters:[:],strict:true)]
        let noArgumentsJSON = try JSONSerialization.jsonObject(with:noArguments.encode()) as? [String:Any]
        guard let tools = noArgumentsJSON?["tools"] as? [[String:Any]], tools.first?["parameters"] == nil,
              tools.first?["strict"] as? Bool == true else {
            throw InferenceError("Empty typed tool parameters must be omitted")
        }
        try foundationProjectionConstraints()
        try foundationOriginalValidationAndArrayShape()
        try untypedAndUnicodeToolSchemas()
        try rootFoundationMaps()
        try composedFoundationSchemas()
        try await ordinaryToolCredentialName()
        try await exactLedgerBinding()
        try toolResultRequestBodyLimit()
        try foundationProjectionEnvelopeLimit()
        var typed = ChatRequest(input:[
            .message(.user, [.text("before"), .image(dataURL:"data:image/png;base64,AA==",detail:.high),
                             .video(dataURL:"data:video/mp4;base64,AA==",intervalUs:10..<20,temporal:.paired)]),
            .call(id:"a",name:"read",arguments:["position":.integer(9007199254740993)]),
            .result(id:"a",output:"ok")])
        typed.tools = [.init(name:"read",description:"read",parameters:["type":.string("object")])]
        typed.toolChoice = .named("read")
        guard let wire = try JSONSerialization.jsonObject(with:typed.encode()) as? [String:Any],
              let items = wire["input"] as? [[String:Any]], items.count == 3,
              let parts = items[0]["content"] as? [[String:Any]], parts.count == 3,
              parts[1]["detail"] as? String == "high", parts[2]["start_us"] as? Int == 10,
              parts[2]["end_us"] as? Int == 20, parts[2]["temporal_mode"] as? String == "paired",
              items[1]["arguments"] as? String == "{\"position\":9007199254740993}",
              items[2]["call_id"] as? String == "a",
              (wire["tool_choice"] as? [String:Any])?["name"] as? String == "read"
        else { throw InferenceError("Typed request encoding") }
        let targets = ["readTaskStatus":"tasks/v1"]
        let args = CommandLine.arguments
        if args.count == 6 && args[1] == "--interrupt" {
            let l = try KernstrideToolLedger(session:UUID(uuidString:args[3])!,directory:URL(fileURLWithPath:args[2]),targets:targets)
            try await l.start(request:UUID(uuidString:args[4])!,scope:"read-only")
            _ = try await l.dispatch(name:"readTaskStatus",target:"tasks/v1", arguments:args[5]) { _ in
                _exit(77)
            }
            throw InferenceError("Failed to simulate interrupted tool")
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at:root) }
        let id = UUID(), request = UUID()
        let ledger = try KernstrideToolLedger(session:id,directory:root,targets:targets)
        let count = Counter()
        let tool = try KernstrideTool(name:"readTaskStatus",target:"tasks/v1",description:"Look up task status using its name.",
            schema:StatusQuery.generationSchema,ledger:ledger) { call in
            guard call.scope == "read-only" else { throw InferenceError("Unauthorized") }
            return await count.invoke()
        }
        try await ledger.start(request:request,scope:"read-only")
        if args.count == 1 {
            try await rootToolCredentialHandoff(ledger)
            try await ledgerHistoryReceipts(ledger)
            for prefix in ["file://remote-host", "https://example.invalid"] {
                let remote = URL(string:prefix + root.path)!
                guard (try? KernstrideToolLedger(session:UUID(),directory:remote,targets:targets)) == nil else {
                    throw InferenceError("Remote tool directory accepted")
                }
            }
            let numbers = #"{"n":[9007199254740993,9223372036854775807,18446744073709551615]}"#
            let large = try await ledger.authorize(callID:"large",name:tool.name,arguments:numbers)
            let generated = try GeneratedContent(json:large)
            let numericTool = try KernstrideTool(name:tool.name,target:"tasks/v1",description:"read",
                schema:StatusQuery.generationSchema,ledger:ledger) { call in
                guard call.target == "tasks/v1", try await ledger.unresolved().isEmpty else {
                    throw InferenceError("Active call reported as interrupted")
                }
                return String(decoding:call.arguments,as:UTF8.self)
            }
            guard try await numericTool.call(arguments:generated) == numbers,
                  try await ledger.originalPayload(name:tool.name,callID:"large",generated:generated.jsonString) == large,
                  try await ledger.historyCall(name:tool.name,callID:"large",generated:generated.jsonString).arguments == numbers
            else { throw InferenceError("Lost 64-bit tool arguments") }
            let distinct = #"{"café":"second","café":1,"nested":[{"café":2,"café":"first"}]}"#
            let exact = try ToolHistory.arguments(distinct)
            let both = try await ledger.authorize(callID:"unicode",name:tool.name,arguments:distinct)
            let sdkArgs = try GeneratedContent(json:both)
            let dispatch = try await numericTool.call(arguments:sdkArgs)
            let replay = try await ledger.historyCall(name:tool.name,callID:"unicode",generated:sdkArgs.jsonString).arguments
            let resumed = try await ledger.resume(callID:"unicode",target:"tasks/v1") { _ in
                throw InferenceError("Completed call was dispatched again")
            }
            guard [dispatch,replay,resumed].allSatisfy({ $0.utf8.elementsEqual(exact.utf8) }) else {
                throw InferenceError("Lost Unicode keys during tool dispatch, replay or resume")
            }
            let oldArguments = #"{"a":"/sample","z":2}"#
            let oldPayload = try await ledger.authorize(callID:"legacy-bytes",name:tool.name,arguments:oldArguments)
            let oldKey = try KernstrideToolLedger.arguments(Data(oldPayload.utf8))[KernstrideToolLedger.field] as! String
            let oldFile = root.appendingPathComponent(id.uuidString).appendingPathComponent(oldKey + ".json")
            var oldRecord = try KernstrideToolLedger.arguments(Data(contentsOf:oldFile))
            var oldBinding = oldRecord["invocation"] as! [String:Any]
            let legacyBytes = try JSONSerialization.data(
                withJSONObject:KernstrideToolLedger.arguments(Data(oldArguments.utf8)),options:.sortedKeys)
            oldBinding["arguments"] = legacyBytes.base64EncodedString()
            oldRecord["invocation"] = oldBinding
            oldRecord.removeValue(forKey:"nativeArguments")
            try JSONSerialization.data(withJSONObject:oldRecord).write(to:oldFile,options:.atomic)
            let oldAgain = try await ledger.authorize(callID:"legacy-bytes",name:tool.name,arguments:oldArguments)
            let oldProjected = try GeneratedContent(json:oldAgain)
            guard try await numericTool.call(arguments:oldProjected) == String(decoding:legacyBytes,as:UTF8.self),
                  try await ledger.historyCall(name:tool.name,callID:"legacy-bytes",
                                               generated:oldProjected.jsonString).arguments == oldArguments else {
                throw InferenceError("Legacy ledger arguments failed to replay")
            }
            let changed = try GeneratedContent(json:large.replacingOccurrences(of:"9007199254740993",with:"7"))
            guard (try? await numericTool.call(arguments:changed)) == nil,
                  (try? await ledger.resume(callID:"large",target:"tasks/v2") { _ in "other" }) == nil else {
                throw InferenceError("Changed target or arguments accepted")
            }
            let sibling = try KernstrideToolLedger(session:id,directory:root,targets:targets)
            try await sibling.start(request:request,scope:"read-only")
            let live = try await ledger.authorize(callID:"live",name:tool.name,arguments:"{}")
            _ = try await ledger.dispatch(name:tool.name,target:"tasks/v1",arguments:live) { _ in
                guard try await sibling.unresolved().isEmpty else { throw InferenceError("Live dispatch in recovery") }
                return "ok"
            }
            let foreign = try KernstrideToolLedger(session:id,directory:root,targets:[tool.name:"tasks/v2"])
            if (try? await foreign.start(request:request,scope:"read-only")) != nil {
                throw InferenceError("Changed target restored")
            }
            let payload = try await ledger.authorize(callID:"one",name:tool.name,arguments:#"{"task":"test"}"#)
            for bad in [#"{"n":2,"n":1}"#, #"{"nested":[{"n":1,"\u006e":2}]}"#] {
                if (try? await ledger.authorize(callID:"duplicate", name:tool.name, arguments:bad)) != nil {
                    throw InferenceError("Duplicate argument authorized")
                }
            }
            for duplicate in [#""task":"test","task":"other""#, #""task":"other","\u0074ask":"test""#] {
                let bad = payload.replacingOccurrences(of:#""task":"test""#, with:duplicate)
                guard bad != payload, (try? await ledger.dispatch(name:tool.name,target:"tasks/v1", arguments:bad) { _ in
                    await count.invoke()
                }) == nil else { throw InferenceError("Duplicate argument dispatched") }
            }
            guard await count.calls == 0 else { throw InferenceError("Invalid dispatch executed") }
            let input = try GeneratedContent(json:payload)
            async let a = tool.call(arguments:input)
            async let b = tool.call(arguments:input)
            let values = try await [a,b]
            guard values[0] == values[1], await count.calls == 1 else { throw InferenceError("Duplicate execution") }
            let next = try await ledger.authorize(callID:"two",name:tool.name,arguments:#"{"task":"test"}"#)
            _ = try await tool.call(arguments:GeneratedContent(json:next))
            guard await count.calls == 2 else { throw InferenceError("Distinct calls coalesced") }
            let reopened = try KernstrideToolLedger(session:id,directory:root,targets:targets)
            try await reopened.start(request:request,scope:"read-only")
            let restored = try await reopened.dispatch(name:tool.name,target:"tasks/v1", arguments:payload) { _ in await count.invoke() }
            guard restored == values[0], await count.calls == 2 else { throw InferenceError("Lost result") }
            async let first = ledger.authorize(callID:"parallel", name:"readTaskStatus", arguments:"{}")
            async let second = reopened.authorize(callID:"parallel", name:"readTaskStatus", arguments:"{}")
            let credentials = try await [first,second]
            guard credentials[0] == credentials[1] else { throw InferenceError("Duplicate registration") }
            if (try? await reopened.authorize(callID:"one",name:tool.name,arguments:"{}")) != nil {
                throw InferenceError("Conflicting replay")
            }
            let interrupted = try await ledger.authorize(callID:"crash", name:tool.name, arguments:"{}")
            let child = Process()
            child.executableURL = URL(fileURLWithPath:args[0])
            child.arguments = ["--interrupt",root.path,id.uuidString,request.uuidString,interrupted]
            try child.run()
            child.waitUntilExit()
            guard child.terminationStatus == 77, try await reopened.unresolved().first?.callID == "crash" else {
                throw InferenceError("Missing interrupted call")
            }
            if (try? await reopened.dispatch(name:tool.name,target:"tasks/v1",arguments:interrupted) { _ in await count.invoke() }) != nil {
                throw InferenceError("Blind retry")
            }
            do {
                _ = try await reopened.reconcile(callID:"crash") { _ in .unknown }
                throw CancellationError()
            } catch is InferenceError {}
            guard try await reopened.unresolved().first?.callID == "crash" else {
                throw InferenceError("Lost unknown outcome")
            }
            _ = try await reopened.reconcile(callID:"crash") { _ in .completed("receipt") }
            let receipt = try await ledger.resume(callID:"crash",target:"tasks/v1") { _ in await count.invoke() }
            guard receipt == "receipt", await count.calls == 2 else { throw InferenceError("Reconciliation failed") }
            let retry = try await ledger.authorize(callID:"retry", name:tool.name, arguments:"{}")
            _ = try? await ledger.dispatch(name:tool.name,target:"tasks/v1", arguments:retry) { _ in throw InferenceError("Not executed") }
            _ = try await reopened.reconcile(callID:"retry") { _ in .notExecuted }
            async let c = ledger.dispatch(name:tool.name,target:"tasks/v1", arguments:retry) { _ in await count.invoke() }
            async let d = reopened.dispatch(name:tool.name,target:"tasks/v1", arguments:retry) { _ in await count.invoke() }
            let pair = try await [c,d]
            guard pair[0] == pair[1], await count.calls == 3 else { throw InferenceError("Duplicate retry") }
            let key = try await ledger.authorize(callID:"stable",name:tool.name,arguments:"{}")
            _ = try? await ledger.dispatch(name:tool.name,target:"tasks/v1",arguments:key) { _ in throw InferenceError("Timeout") }
            _ = try await reopened.reconcile(callID:"stable") { _ in .retryWithSameIdempotencyKey }
            _ = try await reopened.resume(callID:"stable",target:"tasks/v1") { call in
                guard call.request == request, call.callID == "stable" else { throw InferenceError("Changed key") }
                return await count.invoke()
            }
            guard await count.calls == 4 else { throw InferenceError("Idempotent retry") }
            let invalid = try KernstrideToolLedger(session:id,directory:root,targets:targets)
            if (try? await invalid.start(request:request,scope:"other")) != nil { throw InferenceError("Scope replay") }
            try await ledger.finish(request:request)
            try await ledger.start(request:UUID(),scope:"read-only")
            if (try? await tool.call(arguments:input)) != nil { throw InferenceError("Replay") }
            let record = try KernstrideToolLedger.arguments(Data(large.utf8))
            let legacyKey = record[KernstrideToolLedger.field] as! String
            let file = root.appendingPathComponent(id.uuidString).appendingPathComponent(legacyKey + ".json")
            var legacy = try KernstrideToolLedger.arguments(Data(contentsOf:file))
            var invocation = legacy["invocation"] as! [String:Any]
            invocation.removeValue(forKey:"target")
            legacy["invocation"] = invocation
            try JSONSerialization.data(withJSONObject:legacy).write(to:file, options:.atomic)
            let migrated = try KernstrideToolLedger(session:id,directory:root,targets:targets)
            guard (try? await migrated.start(request:request,scope:"read-only")) == nil else {
                throw InferenceError("Legacy target was inferred")
            }
            try await migrated.start(request:UUID(),scope:"read-only")
            print("Tool credential and concurrent duplicate checks passed")
            return
        }
        guard args.count == 4 else { throw InferenceError("Expected executable checkpoint mode") }
        // Darwin O_EXLOCK shares the advisory lock used by model_lock.hpp.
        let path = "/private/tmp/kernstride-real-model-\(geteuid()).lock"
        let fd = open(path, O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_EXLOCK, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { close(fd) }
        var lockInfo = stat()
        guard fstat(fd, &lockInfo) == 0, lockInfo.st_uid == geteuid(), lockInfo.st_nlink == 1,
              lockInfo.st_mode & S_IFMT == S_IFREG else { throw POSIXError(.EACCES) }
        let executable = URL(fileURLWithPath:args[1])
        let remote = URL(string:"https://example.invalid/model")!
        for (binary, checkpoint) in [(remote, executable), (executable, remote)] {
            do {
                _ = try KernstrideRuntime(executable:binary, checkpoint:checkpoint, context:8192)
                throw InferenceError("Non-file URL accepted")
            } catch let e as InferenceError where e.description.hasPrefix("Expected a local") {}
        }
        let speech = try KernstrideRuntime(speechExecutable:executable)
        guard (try? KernstrideLanguageModel(runtime:speech)) == nil else {
            throw InferenceError("Speech accepted as chat")
        }
        let runtime = try KernstrideRuntime(executable:executable,checkpoint:args[2],
                                            context:8192,mode:args[3])
        if ProcessInfo.processInfo.environment["KS_TEST_LEDGER_SESSION_ONLY"] == "1" {
            try await ledgerSessionRegistration(runtime)
            print("Foundation Models ledger session registration checks passed")
            return
        }
        if ProcessInfo.processInfo.environment["KS_TEST_HISTORY_ONLY"] == "1" {
            try await historyCleanupAtTerminal(runtime)
            print("Foundation Models history terminal checks passed")
            return
        }
        var query = ChatRequest(input:[.message(.user,[.text("List the planets in order.")])])
        query.maxOutputTokens = 24
        let prepared = try runtime.prepare(.chat(query))
        let budget = prepared.countInputTokens
        guard prepared.chatResources.output_tokens == 24, prepared.chatResources.input_tokens == budget,
              prepared.chatResources.state_bytes > 0, prepared.mediaResources.isEmpty else {
            throw InferenceError("Incorrect chat resources")
        }
        let info = try JSONSerialization.jsonObject(with:runtime.descriptor) as! [String:Any]
        if info["visual"] as? Bool == true {
            guard info["max_visual_tokens"] as? Int == 4096, info["max_media_items"] as? Int == 16,
                  info["max_media_bytes"] as? Int == 536870912, info["max_video_frames"] as? Int == 16,
                  info["max_video_duration_us"] as? Int == 600000000,
                  (info["input_combinations"] as? [[String]])?.contains(["text","image","video"]) == true
            else { throw InferenceError("Incomplete vision limits") }
            if let path = ProcessInfo.processInfo.environment["KS_TEST_MOTION_VIDEO"] {
                let data = try Data(contentsOf: URL(fileURLWithPath: path))
                let url = "data:video/mp4;base64," + data.base64EncodedString()
                let direction = "Which side does the red square move toward? Answer only left or right."
                let location = "Which side of the frame contains the red square? Answer only left or right."
                let cases: [(Range<Int64>?, String, String)] = [
                    (nil, direction, "right"), (0..<1000000, location, "left"), (2000000..<3000000, location, "right")
                ]
                for (interval, question, expected) in cases {
                    let clip = ContentPart.video(dataURL: url, intervalUs: interval)
                    var request = ChatRequest(input: [.message(.user, [clip, .text(question)])])
                    request.maxOutputTokens = 24
                    let result = try await ChatEvents.read(runtime.events(.chat(request)))
                    let sides = result.answer.lowercased().split { !$0.isLetter }.filter { $0 == "left" || $0 == "right" }
                    guard sides == [Substring(expected)] else { throw InferenceError("Motion answer: " + result.answer) }
                }
                if let reverse = ProcessInfo.processInfo.environment["KS_TEST_REVERSE_VIDEO"] {
                    let other = try Data(contentsOf: URL(fileURLWithPath: reverse))
                    let backward = ContentPart.video(dataURL: "data:video/mp4;base64," + other.base64EncodedString())
                    let forward = ContentPart.video(dataURL: url)
                    let ask = ContentPart.text("Which direction does the red square move in each clip? Give left or right for each in order.")
                    for (a, b, expected) in [(forward, backward, ["right", "left"]), (backward, forward, ["left", "right"])] {
                        var request = ChatRequest(input: [.message(.user, [.text("Clip 1:"), a, .text("Clip 2:"), b, ask])])
                        request.maxOutputTokens = 24
                        let answer = try await ChatEvents.read(runtime.events(.chat(request))).answer
                        let words = answer.lowercased().split { !$0.isLetter }.map(String.init)
                        guard words.filter({ $0 == "left" || $0 == "right" }) == expected else {
                            throw InferenceError("Motion order: " + answer)
                        }
                    }
                    print("Swapped video order passed")
                }
                print("Motion and both interval answers passed")
            }
            let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAACXBIWXMAAAABAAAAAQBPJcTWAAAAJ0lEQVR4nO3NQQkAAAgEMA/sn9kUPg62Ass8W4FAIBAIBAKBQNASHAgtAH50KtfgAAAAAElFTkSuQmCC"
            var parts: [ContentPart] = [.text("Inspect"), .image(dataURL:png, detail:.original)]
            // Optional fixture: three 64x64 frames at one frame per second.
            if let path = ProcessInfo.processInfo.environment["KS_TEST_RESOURCE_VIDEO"] {
                let data = try Data(contentsOf:URL(fileURLWithPath:path))
                parts.append(.video(dataURL:"data:video/mp4;base64," + data.base64EncodedString()))
            }
            let visual = try runtime.prepare(.chat(ChatRequest(input:[.message(.user, parts)])))
            let chat = visual.chatResources
            guard visual.mediaResources.count == parts.count - 1, let first = visual.mediaResources.first,
                  first.width == 32, first.height == 32, first.grid_width == 1, first.grid_height == 1,
                  visual.mediaFormats.first?.channels == 4, visual.mediaFormats.first?.colorFormat == "BGRA8-sRGB",
                  visual.mediaFormats.first?.intervalUs == nil, visual.mediaFormats.first?.timestampsUs == [],
                  first.visual_tokens == 1, first.video == 0, chat.media_workspace_bytes > chat.decoded_bytes,
                  chat.input_tokens == visual.countInputTokens, chat.output_tokens == 4096 else {
                throw InferenceError("Incorrect image resources")
            }
            if visual.mediaResources.count == 2 {
                let video = visual.mediaResources[1]
                guard visual.mediaFormats[1].timestampsUs == [0, 1000000, 2000000],
                      visual.mediaFormats[1].intervalUs == 0..<3000000, video.video == 1, video.sampled_frames == 3, video.temporal_groups == 3,
                      video.visual_tokens == 12, chat.visual_tokens == 13, chat.video_frames == 3,
                      chat.input_pixels == 13312, chat.decoded_bytes == 106496 else {
                    throw InferenceError("Incorrect mixed resources")
                }
                if let path = ProcessInfo.processInfo.environment["KS_TEST_RESOURCE_VIDEO"] {
                    let data = try Data(contentsOf:URL(fileURLWithPath:path))
                    let clip = ContentPart.video(dataURL:"data:video/mp4;base64," + data.base64EncodedString(),
                                                 intervalUs:1000000..<3000000, temporal:.paired)
                    var clipQuery = ChatRequest(input:[.message(.user,[clip, .text("Describe the frames in chronological order.")])])
                    clipQuery.maxOutputTokens = 24
                    let sliced = try runtime.prepare(.chat(clipQuery))
                    guard sliced.mediaFormats.first?.intervalUs == 1000000..<3000000,
                          sliced.mediaFormats.first?.timestampsUs == [1000000,2000000] else {
                        throw InferenceError("Incorrect clip time range")
                    }
                    let result = try await ChatEvents.read(sliced.events(session:"video-range"))
                    guard !result.answer.isEmpty else { throw InferenceError("Empty clip answer") }
                    try runtime.reset(session:"video-range")
                    let bad = ContentPart.video(dataURL:"data:video/mp4;base64,AA==")
                    guard (try? runtime.prepare(.chat(ChatRequest(input:[.message(.user,[bad])])))) == nil else {
                        throw InferenceError("Accepted invalid video")
                    }
                }
                print("Mixed image and overlapping video resources passed")
            }
        }
        query.input = []
        var invalid = prepared.events(session:"prepared\0x").makeAsyncIterator()
        do {
            _ = try await invalid.next()
            throw InferenceError("Invalid session admitted")
        } catch let error as InferenceError where error.description == "Invalid session" {}
        var checked = false
        for try await data in prepared.events(session:"prepared") {
            let event = try JSONSerialization.jsonObject(with:data) as? [String:Any]
            guard let response = event?["response"] as? [String:Any],
                  let usage = response["usage"] as? [String:Any] else { continue }
            guard budget > 0, usage["input_tokens"] as? Int == budget,
                  let details = usage["output_tokens_details"] as? [String:Any],
                  let proposed = details["draft_tokens"] as? Int,
                  let accepted = details["accepted_draft_tokens"] as? Int,
                  let rejected = details["rejected_draft_tokens"] as? Int,
                  proposed == accepted + rejected,
                  args[3] != "mtp" || (details["max_physical_rows"] as? Int == 3 && rejected > 0)
            else { throw InferenceError("Prepared token budget or draft diagnostics") }
            checked = true
        }
        var duplicate = prepared.events(session:"prepared").makeAsyncIterator()
        guard checked else { throw InferenceError("Missing terminal usage") }
        do {
            _ = try await duplicate.next()
            throw InferenceError("Duplicate prepared generation")
        } catch let error as InferenceError where error.description == "Prepared request already consumed" {}
        do {
            try runtime.reset(session:"prepared\0x")
            throw InferenceError("Invalid reset accepted")
        } catch let error as InferenceError where error.description == "Invalid session" {}
        guard try runtime.contextLimit(session:"prepared") == runtime.contextLimit else {
            throw InferenceError("Resident session capacity")
        }
        try runtime.reset(session:"prepared")
        guard (try? runtime.contextLimit(session:"prepared")) == nil else {
            throw InferenceError("Reset session still resident")
        }
        var anonymous = ChatRequest(input:[.message(.user,[.text("Hello")])])
        anonymous.maxOutputTokens = 1
        _ = try await ChatEvents.read(runtime.events(.chat(anonymous)))
        print("Prepared request budget, single consumption and draft diagnostics passed")
        if ProcessInfo.processInfo.environment["KS_TEST_PREPARED_ONLY"] == "1" { return }
        let model = try KernstrideLanguageModel(runtime:runtime,session:id,ledger:ledger)
        print("Tool probes parallel=\(model.parallelTools) required=\(model.requiredTools) named=\(model.namedTools)")
        var question = ChatRequest(input:[.message(.user,[.text("What is 7+5? Respond only with the number.")])])
        question.reasoning = true
        question.maxOutputTokens = 512
        let result = try await ChatEvents.read(runtime.events(.chat(question), session:"reasoning"))
        guard result.reasoning > 0, result.answer.trimmingCharacters(in:.whitespacesAndNewlines) == "12" else {
            throw InferenceError("Reasoning isolation or usage")
        }
        print("Reasoning tokens \(result.reasoning), answer verified")
        let session = try model.makeSession(tools:[tool])
        let reply = try await session.respond(to:"Call readTaskStatus exactly once for task test. Return the exact status received.")
        guard reply.content.contains("KS_VERIFIED_5821"), await count.calls == 1 else { throw InferenceError("Tool result missing") }
        try await ledger.finish(request:request)
        print("Foundation Models tool result verified")
    }
}
