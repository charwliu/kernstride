#!/usr/bin/env python3
"""Exercise paragraph IDs, context rollover and PCM over the public speech stream.

Pass a build directory and a Qwen CustomVoice checkpoint. --rollover CORPUS
streams one natural paragraph per line until the window resets.
"""
import argparse
import base64
import json
from pathlib import Path
import signal
import subprocess
import time
import wave


SAMPLES = [
    "第一天早晨，邮差骑着蓝色自行车经过广场。猫咪在窗边等他。",
    "第二天傍晚，图书管理员把三本新书放回架子。窗外开始下雨。",
    "第三天中午，兄妹在河边找到一把红色雨伞。他们把雨伞交给了车站。",
]


def paragraph(process, text, index, *, locale="zh-CN", expanded=False):
    started = time.monotonic()
    first_audio = None
    request = dict(text=text, locale=locale, voice="vivian", paragraph=index)
    if expanded:
        request["expanded_standalone_letters"] = True
    process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
    process.stdin.flush()
    frames = 0
    pcm = bytearray()
    max_lag = 0.0
    while line := process.stdout.readline():
        event = json.loads(line)
        assert event.get("paragraph") == index, event
        assert event["sample_rate"] == 24000, event
        if event["type"] == "speech.audio":
            elapsed = time.monotonic() - started
            if first_audio is None:
                first_audio = elapsed
            max_lag = max(max_lag, elapsed - first_audio - frames / 24000)
            payload = base64.b64decode(event["audio"])
            assert frames == event["start_frame"] and len(payload) == 2 * event["frames"]
            frames += event["frames"]
            pcm.extend(payload)
        elif event["type"] == "speech.completed":
            assert frames > 0 and frames == event["frames"], event
            return event, bytes(pcm), first_audio, time.monotonic() - started, max_lag
        else:
            raise AssertionError(event)
    raise RuntimeError("KernStride ended before completing the paragraph")


def save(path, pcm):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", ""))
        audio.writeframes(pcm)


def verify_rollover(process, corpus, recordings):
    position = 0
    rolled = False
    for index, source in enumerate(corpus, start=1):
        print(f"START paragraph {index}, {position} cached positions", flush=True)
        signal.alarm(120)
        event, pcm, first, elapsed, max_lag = paragraph(process, source, index)
        signal.alarm(0)
        metrics = dict(paragraph=index, previous_position=position, first_audio=first, elapsed=elapsed,
                       audio_seconds=event["frames"] / 24000, position=event["context_positions"],
                       resets=event["context_resets"], stream_lag=max_lag)
        print(json.dumps(metrics), flush=True)
        if recordings:
            save(recordings / f"paragraph-{index}.wav", pcm)
        if index == 1:
            assert metrics["resets"] == 1, metrics
        elif rolled:
            assert metrics["resets"] == 0 and metrics["position"] > position, metrics
            print(f"PASS: accumulated to {position_before_rollover} positions and continued after rollover", flush=True)
            return
        elif metrics["resets"]:
            assert metrics["resets"] == 1 and 0 < metrics["position"] < position, metrics
            assert position >= 7680, metrics
            position_before_rollover = position
            rolled = True
        else:
            assert metrics["position"] > position, metrics
        position = metrics["position"]
    raise AssertionError("Corpus ended before rollover and the subsequent paragraph")


def verify_short(process, recordings):
    position = 0
    for index, text in enumerate(SAMPLES, start=1):
        event, pcm, *_ = paragraph(process, text, index)
        assert event["context_resets"] == (index == 1), event
        assert event["context_positions"] > position, event
        position = event["context_positions"]
        if recordings:
            save(recordings / f"paragraph-{index}.wav", pcm)
        if index == 1:
            reference = pcm

    event, pcm, *_ = paragraph(process, SAMPLES[0], 1)
    assert event["context_resets"] == 1 and pcm == reference, event
    print("PASS: paragraph IDs, contiguous PCM, retained context, and byte-identical restart", flush=True)

    # A wide source gap exercises the reservation without minutes of PCM.
    wide = SAMPLES[1] + " " * 2300 + SAMPLES[2]
    event, rolled, *_ = paragraph(process, wide, 2)
    assert event["context_resets"] == 1, event
    event, fresh, *_ = paragraph(process, wide, 1)
    assert event["context_resets"] == 1 and rolled == fresh, event
    print("PASS: automatic reset before a paragraph that needs the remaining window", flush=True)

    event, *_ = paragraph(process, "Please read the letters cue and ess aloud.", 1, locale="en-US")
    assert event["context_resets"] == 1, event
    position = event["context_positions"]
    event, *_ = paragraph(process, "The next letters are bee and dee.", 2, locale="en-US", expanded=True)
    assert event["context_resets"] == 0 and event["context_positions"] > position, event
    print("PASS: expanded reader letters preserve the paragraph stream", flush=True)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("build", type=Path)
    options.add_argument("model", type=Path)
    options.add_argument("--rollover", type=Path, metavar="CORPUS")
    options.add_argument("--recordings", type=Path)
    args = options.parse_args()
    if args.recordings:
        args.recordings.mkdir(parents=True, exist_ok=True)

    def timed_out(*_):
        raise TimeoutError("Paragraph did not complete within two minutes")

    signal.signal(signal.SIGALRM, timed_out)
    command = [args.build / "kernstride", "speech", "stream", "--model", args.model.resolve()]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as process:
        try:
            if args.rollover:
                corpus = [line.strip() for line in args.rollover.read_text(encoding="utf-8").splitlines() if line.strip()]
                verify_rollover(process, corpus, args.recordings)
            else:
                signal.alarm(120)
                verify_short(process, args.recordings)

        except BaseException:
            process.terminate()
            raise
        finally:
            signal.alarm(0)
            process.stdin.close()
            try:
                code = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
        assert code == 0, code


if __name__ == "__main__":
    main()
