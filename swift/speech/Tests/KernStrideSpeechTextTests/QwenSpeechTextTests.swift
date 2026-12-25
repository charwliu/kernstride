import KernStrideSpeechText
import Testing

@Test func fractionsAreOptIn() {
    let text = "1/262,144 and 1/2 cup"
    #expect(QwenSpeechText.passages(text) == [text])
    #expect(QwenSpeechText.containsEnglishFraction(in: text))
    #expect(QwenSpeechText.passages(text, mode: .englishReading)
            == ["one over two hundred sixty-two thousand one hundred forty-four and a half of a cup"])
    #expect(QwenSpeechText.passages("1/99 + 1/100", mode: .englishReading)
            == ["one ninety-ninth.", "Plus one over one hundred"])
}

@Test func additionReturnsPlaybackPassages() {
    let text = "Add 1/512 inch\n+ 3/4 cup + 2/3 kg, then stir."
    #expect(QwenSpeechText.passages(text, mode: .englishReading)
            == ["Add one over five hundred twelve of an inch", "Plus three quarters of a cup.",
                "Plus two thirds of a kilogram, then stir."])
    #expect(QwenSpeechText.passages("Take 1/2 of the batch.\nNow stir.", mode: .englishReading)
            == ["Take one half of the batch.\nNow stir."])
}

@Test(arguments: ["Date: 12/25", "on 12/25", "2026/12/25", "12 / 25 / 2026", "v1/2", "version 1/2",
                  "docs/1/2.pdf", #"C:\tmp\1/2"#, "/tmp/1/2", "https://example.test/1/2", "1/0",
                  "1/2 + 1/0", "1/2/3", "01/02"])
func nonFractionTextIsPreserved(_ text: String) {
    #expect(QwenSpeechText.passages(text, mode: .englishReading) == [text])
}

@Test func chineseFractionsDoNotRequireUnits() {
    #expect(QwenSpeechText.passages("把1、1/2、1/4、1/8英寸依次加起来", mode: .chineseReading)
            == ["把1、二分之一、四分之一、八分之一英寸依次加起来"])
    #expect(QwenSpeechText.passages("+1/512英寸+1/1024英寸+1/2048英寸", mode: .chineseReading)
            == ["加五百一十二分之一英寸，加一千零二十四分之一英寸，加二千零四十八分之一英寸"])
    #expect(QwenSpeechText.passages("1/2 + 1/4 + 1/8", mode: .chineseReading)
            == ["二分之一，加四分之一，加八分之一"])
    #expect(QwenSpeechText.passages("取1/2kg、1/4箱、1/262,144", mode: .chineseReading)
            == ["取二分之一kg、四分之一箱、二十六万二千一百四十四分之一"])
    let text = "+1/512英寸+1/262144英寸。"
    #expect(QwenSpeechText.passages(text, mode: .chineseReading)
            == ["加五百一十二分之一英寸，加二十六万二千一百四十四分之一英寸。"])
    #expect(QwenSpeechText.passages("长度2／3 英尺 ＋ 3⁄4厘米。", mode: .chineseReading)
            == ["长度三分之二英尺，加四分之三厘米。"])
    let invalid = "日期2026/1/2，路径/1/2米，另有1/2英寸+1/0英寸。"
    #expect(QwenSpeechText.passages(invalid, mode: .chineseReading) == [invalid])
}
