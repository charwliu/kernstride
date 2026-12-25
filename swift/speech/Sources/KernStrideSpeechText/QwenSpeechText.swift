import Foundation

/// Opt-in preparation for Qwen speech. Each returned string is a synthesis
/// request. The caller owns playback and any positions in the original text.
public enum QwenSpeechText {
    public enum Mode: Sendable {
        case verbatim
        case englishReading
        case chineseReading
    }

    private static let fractionInteger = #"(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|0|[1-9][0-9]*)"#
    private static let chineseFractionTerm = #"(?<![\p{Latin}\p{N}/⁄／\\._=%−-])(?<![0-9],)(\#(fractionInteger))\h*[/⁄／]\h*(\#(fractionInteger))(?![\p{N}/⁄／\\_=-]|[.,][\p{Latin}\p{N}]|\h*[/⁄／\\]|[\p{Latin}\p{Han}]+[/⁄／\\])"#
    private static let chineseFractionQuantity = try! NSRegularExpression(pattern: chineseFractionTerm)
    private static let chineseFractions = try! NSRegularExpression(
        pattern: #"(?:[+＋]\s*)?\#(chineseFractionTerm)(?:\h*[\p{L}°℃℉%]*\s*[+＋]\s*\#(chineseFractionTerm))*(?:\h+(?=\p{Han}))?"#)
    private static let chineseNonFractionPrefix = try! NSRegularExpression(
        pattern: #"(?i)(?:[/⁄／\\]\h*|(?:日期|版本(?:号|號)?|路径|路徑)\h*[:：]?\h*)\z"#)

    private static let englishMeasurePlurals = ["foot": "feet", "inch": "inches"]
    private static let englishMeasureNames: [String: String] = {
        var units = [
            "ft": "foot", "yd": "yard", "mi": "mile", "mm": "millimeter", "cm": "centimeter", "m": "meter",
            "km": "kilometer", "mg": "milligram", "g": "gram", "kg": "kilogram", "oz": "ounce", "lb": "pound",
            "lbs": "pound", "ml": "milliliter", "l": "liter", "tsp": "teaspoon", "tbsp": "tablespoon",
            "pt": "pint", "qt": "quart", "gal": "gallon", "ms": "millisecond", "s": "second",
            "sec": "second", "min": "minute", "hr": "hour", "inch": "inch", "cup": "cup", "day": "day",
        ]
        for name in Set(units.values) {
            units[name] = name
            units[englishMeasurePlurals[name] ?? name + "s"] = name
        }
        return units
    }()
    private static let englishFractionTerm = {
        // Expand common abbreviations. Ordinary unit words can follow the fraction in the source.
        let units = englishMeasureNames.keys.sorted().joined(separator: "|")
        return #"(?<![\p{L}\p{N}/⁄／\\._:=%−-])(?<![0-9],)(\#(fractionInteger))\h*[/⁄／]\h*(\#(fractionInteger))(?:\h*((?i:\#(units))))?(?![\p{L}\p{N}/⁄／\\_:=%-]|[.,][\p{L}\p{N}]|\h*[/⁄／\\])"#
    }()
    private static let englishFractionQuantity = try! NSRegularExpression(pattern: englishFractionTerm)
    private static let englishFractions = try! NSRegularExpression(
        pattern: #"(?:[+＋]\s*)?\#(englishFractionTerm)(?:\s*[+＋]\s*\#(englishFractionTerm))*"#)
    private static let nonFractionPrefix = try! NSRegularExpression(
        pattern: #"(?i)(?:[/⁄／\\]\h*|\b(?:date|version|ver\.?|v|build|path|release)\h*[:=]?\h+)\z"#)
    private static let datePrefix = try! NSRegularExpression(pattern: #"(?i)\b(?:on|dated|until|since)\h+\z"#)
    private static let fractionOfSuffix = try! NSRegularExpression(pattern: #"(?i)\A\h+of\b"#)
    private static let englishFractionOverThreshold: Int64 = 100

    public static func containsEnglishFraction(in text: String) -> Bool {
        englishFractions.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    public static func passages(_ text: String, mode: Mode = .verbatim) -> [String] {
        switch mode {
        case .verbatim: return [text]
        case .chineseReading: return [chineseFractionSums(in: text)]
        case .englishReading: return englishReadingPassages(text)
        }
    }

    private static func englishReadingPassages(_ text: String) -> [String] {
        let source = text as NSString
        let matches = englishFractions.matches(in: text, range: NSRange(location: 0, length: source.length))
        guard !matches.isEmpty else { return [text] }
        let formatter = NumberFormatter()
        formatter.locale = Locale(identifier: "en-US")
        formatter.numberStyle = .spellOut

        var passages: [String] = []
        var pending = ""
        var cursor = 0
        for match in matches {
            let range = match.range
            pending += source.substring(with: NSRange(location: cursor, length: range.location - cursor))
            let terms = englishFractionPassages(in: source, range: range, formatter: formatter)
            pending += terms[0]
            for term in terms.dropFirst() {
                passages.append(pending)
                pending = term
            }
            cursor = NSMaxRange(range)
        }
        pending += source.substring(from: cursor)
        passages.append(pending)
        return passages
    }

    private static func englishFractionPassages(in source: NSString, range: NSRange,
                                                formatter: NumberFormatter) -> [String] {
        let expression = source.substring(with: range)
        let prefix = source.substring(to: range.location)
        if nonFractionPrefix.firstMatch(in: prefix, range: NSRange(location: 0, length: range.location)) != nil {
            return [expression]
        }

        let raw = expression as NSString
        let leadingPlus = expression.hasPrefix("+") || expression.hasPrefix("＋")
        let matches = englishFractionQuantity.matches(in: expression, range: NSRange(location: 0, length: raw.length))
        var terms: [String] = []
        for match in matches {
            guard let numerator = fractionInteger(in: raw, range: match.range(at: 1)),
                  let denominator = fractionInteger(in: raw, range: match.range(at: 2)), denominator > 0,
                  let top = formatter.string(from: NSNumber(value: numerator)),
                  let bottom = formatter.string(from: NSNumber(value: denominator)) else { return [expression] }
            let unitRange = match.range(at: 3)
            let unit = unitRange.location == NSNotFound ? nil
                : englishMeasureNames[raw.substring(with: unitRange).lowercased()]
            if !leadingPlus, matches.count == 1, unit == nil, (1...31).contains(numerator),
               (1...31).contains(denominator), min(numerator, denominator) <= 12,
               datePrefix.firstMatch(in: prefix, range: NSRange(location: 0, length: range.location)) != nil {
                let suffix = source.substring(from: NSMaxRange(range))
                if fractionOfSuffix.firstMatch(in: suffix, range: NSRange(suffix.startIndex..., in: suffix)) == nil {
                    return [expression]
                }
            }
            if denominator == 1 {
                terms.append(unit.map {
                    top + " " + (numerator == 1 ? $0 : englishMeasurePlurals[$0] ?? $0 + "s")
                } ?? top)
                continue
            }
            let unitArticle = unit == "inch" || unit == "ounce" || unit == "hour" ? "an" : "a"
            let unitSuffix = unit.map { " of \(unitArticle) \($0)" } ?? ""
            if max(numerator, denominator) >= englishFractionOverThreshold {
                terms.append("\(top) over \(bottom)" + unitSuffix)
                continue
            }
            let part: String
            switch denominator {
            case 2: part = numerator == 1 ? "half" : "halves"
            case 4: part = numerator == 1 ? "quarter" : "quarters"
            default: part = englishOrdinal(bottom) + (numerator == 1 ? "" : "s")
            }
            let article = part.hasPrefix("eight") || part.hasPrefix("eleven") ? "an" : "a"
            let fraction = "\(numerator == 1 && unit != nil ? article : top) \(part)"
            terms.append(fraction + unitSuffix)
        }
        // The utterance boundary supplies the pause across an original line break.
        // Keep a sentence pause when splitting several terms on the same line.
        guard let first = terms.first else { return [expression] }
        var passages = [(leadingPlus ? "Plus " : "") + first]
        for index in terms.indices.dropFirst() {
            let previousEnd = NSMaxRange(matches[index - 1].range)
            let between = raw.substring(with: NSRange(location: previousEnd,
                                                      length: matches[index].range.location - previousEnd))
            if !between.contains(where: \.isNewline) { passages[index - 1] += "." }
            passages.append("Plus " + terms[index])
        }
        return passages
    }

    private static func chineseFractionSums(in text: String) -> String {
        let source = text as NSString
        let matches = chineseFractions.matches(in: text, range: NSRange(location: 0, length: source.length))
        guard !matches.isEmpty else { return text }

        let formatter = NumberFormatter()
        formatter.locale = Locale(identifier: "zh-CN")
        formatter.numberStyle = .spellOut
        let output = NSMutableString(string: text)
        for match in matches.reversed() {
            let prefix = source.substring(to: match.range.location)
            let prefixRange = NSRange(location: 0, length: match.range.location)
            if chineseNonFractionPrefix.firstMatch(in: prefix, range: prefixRange) != nil
                || nonFractionPrefix.firstMatch(in: prefix, range: prefixRange) != nil {
                continue
            }
            let expression = source.substring(with: match.range)
            if let spoken = chineseFractionSpeech(expression, formatter: formatter) {
                output.replaceCharacters(in: match.range, with: spoken)
            }
        }
        return output as String
    }

    private static func chineseFractionSpeech(_ expression: String, formatter: NumberFormatter) -> String? {
        let source = expression as NSString
        let matches = chineseFractionQuantity.matches(in: expression, range: NSRange(location: 0, length: source.length))
        var spoken = expression.hasPrefix("+") || expression.hasPrefix("＋") ? "加" : ""
        var previousEnd = 0
        for (index, match) in matches.enumerated() {
            guard let numerator = fractionInteger(in: source, range: match.range(at: 1)),
                  let denominator = fractionInteger(in: source, range: match.range(at: 2)), denominator > 0,
                  let top = formatter.string(from: NSNumber(value: numerator)),
                  let bottom = formatter.string(from: NSNumber(value: denominator)) else { return nil }
            if index > 0 {
                let between = source.substring(with: NSRange(location: previousEnd,
                                                              length: match.range.location - previousEnd))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                // The expression parser guarantees a plus at the end of each gap.
                spoken += between.dropLast().trimmingCharacters(in: .whitespacesAndNewlines) + "，加"
            }
            spoken += (bottom + "分之" + top).replacingOccurrences(of: "〇", with: "零")
            previousEnd = NSMaxRange(match.range)
        }
        return matches.isEmpty ? nil : spoken
    }

    private static func fractionInteger(in source: NSString, range: NSRange) -> Int64? {
        Int64(source.substring(with: range).replacingOccurrences(of: ",", with: ""))
    }

    private static func englishOrdinal(_ cardinal: String) -> String {
        guard let last = cardinal.split(whereSeparator: { $0 == " " || $0 == "-" }).last else { return cardinal }
        let irregular: [Substring: String] = ["one": "first", "two": "second", "three": "third", "five": "fifth",
                                               "eight": "eighth", "nine": "ninth", "twelve": "twelfth"]
        let ordinal = irregular[last] ?? (last.hasSuffix("y") ? last.dropLast() + "ieth" : String(last) + "th")
        return cardinal.dropLast(last.count) + ordinal
    }
}
