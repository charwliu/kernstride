"""Offline mutation tests for the Qwen4 video and reference contracts."""
import hashlib
from fractions import Fraction
import struct
import re
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import visual_reference as audit


class VisualReferenceTests(unittest.TestCase):
    def setUp(self):
        self.base = {key: np.array([1]) for key in audit.DISCRETE}
        self.base.update({key: np.array([1., 2.]) for key in audit.STAGES})
        self.limits = {key: dict(max_abs=0., rmse=0.) for key in audit.STAGES}

    def test_compound_order_errors(self):
        for answer, reversed_order in (("KS2 KS1", True), ("KS2 KS1 KS3 KS3", True),
                                       ("KS1 KS2 KS1 KS3", False), ("KS1 KS3", False)):
            result = audit.score(answer, ["KS1", "KS2", "KS3"])
            self.assertFalse(result["passed"])
            self.assertEqual(result["reordered"], reversed_order)
        self.assertTrue(audit.score("KS1 KS2 KS1", ["KS1", "KS1", "KS2"])["reordered"])

    def test_display_pixels(self):
        from PIL import Image
        pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)*10
        image = Image.fromarray(pixels).convert("RGB")
        stream = dict(width=6, height=4, clean_aperture=(4, 2, 0, 0))

        def render():
            return np.asarray(audit.display_frame(image, audit.display_geometry(stream)))[:, :, 0]

        crop = pixels[1:3, 1:5]
        np.testing.assert_array_equal(render(), crop)
        stream["clean_aperture"] = (4, 2, Fraction(1, 2), Fraction(-1, 2))
        np.testing.assert_array_equal(render(), crop-25)
        stream.update(clean_aperture=(4, 2, 0, 0), sample_aspect_ratio="2:1")
        wide = render()
        np.testing.assert_array_equal(wide[0], [70, 72, 77, 82, 87, 92, 97, 100])
        stream["track_transform"] = (0, -65536, 65536, 0)
        np.testing.assert_array_equal(render(), np.rot90(wide))

    def test_calibration_uses_selected_frame_chroma_location(self):
        stream = dict(width=2, height=2, source_formats={})
        for i, location in enumerate(("center", "bottom", None)):
            stream["source_formats"][i] = ("yuv420p10le", "tv", "bt709", "bt709", "bt709", location)

        def ffmpeg(args, **kwargs):
            if "stdout" in kwargs:
                kwargs["stdout"].write(bytes(12))  # One distinct 2x2 10-bit source.

        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, "probe_data") as probe, \
                patch.object(audit.subprocess, "run", side_effect=ffmpeg) as run:
            root = Path(tmp)
            for i, expected in enumerate(("center", "bottom", None)):
                probe.return_value = stream, ([i, i], [0, 1000000], 2000000)
                _, pages, planes = audit.calibration(root / "clip.mp4", 2, root)
                self.assertEqual(pages, 1)
                self.assertIs(planes[0][0], planes[1][0])
                args = run.call_args.args[0]
                for part in (args[:args.index("-i")], args[args.index("-i")+1:]):
                    locations = [part[n+1] for n, arg in enumerate(part) if arg == "-chroma_sample_location"]
                    self.assertEqual(locations, [expected] if expected else [])
            run.reset_mock()
            probe.return_value = stream, ([0, 1], [0, 1000000], 2000000)
            self.assertEqual(audit.calibration(root / "clip.mp4", 2, root), ("-", 0, [None, None]))
            run.assert_not_called()

    def test_jpeg_chroma_averages_coded_cells_with_half_up_rounding(self):
        y = list(range(9))
        for sx, sy, cb, expected in (
                (1, 1, [0, 1, 5, 1, 0, 6, 7, 8, 9], [1, 6, 8, 9]),
                (2, 1, [0, 5, 1, 6, 7, 9], [1, 6, 7, 9]),
                (2, 2, [0, 5, 7, 9], [0, 5, 7, 9])):
            raw = np.array(y+cb+[255]*len(cb), dtype=np.uint8)
            np.testing.assert_array_equal(audit.jpeg_420(raw, 3, 3, sx, sy), y+expected+[255]*4)

    def test_mjpeg_packet_selection_skips_preroll_and_preserves_source_indexes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit.subprocess, "run") as run:
            clip = Path(tmp) / "clip.mp4"
            clip.write_bytes(b"hiddenABskipCD")
            stream = dict(jpeg_packets={1: (6, 2), 3: (12, 2)})
            run.side_effect = lambda args, **kwargs: self.assertEqual(kwargs["stdin"].read(), b"ABCD")
            audit.decode_sources(clip, stream, [1, 3], [])
            for span in ((-1, 2), (12, 0), (12, 3)):
                stream["jpeg_packets"][3] = span
                with self.assertRaisesRegex(ValueError, "invalid MJPEG packet"):
                    audit.decode_sources(clip, stream, [1, 3], [])
            run.assert_called_once()

    def test_mixed_calibration_requires_compatible_full_range_jpeg(self):
        stream = dict(width=2, height=2)
        with patch.object(audit, "probe_data", return_value=(stream, ([1, 3], [], 0))), \
                patch.object(audit, "decode_sources") as decode:
            for codec, fmt, color_range, location in (
                    ("h264", "yuv444p", "pc", "center"), ("mjpeg", "yuv444p", "tv", "center"),
                    ("mjpeg", "yuv444p10le", "pc", "center"), ("mjpeg", "yuv444p", "pc", "left"),
                    ("mjpeg", "yuv440p", "pc", "center")):
                stream.update(codec_name=codec, source_formats={
                    1: ("yuv420p", color_range, None, None, None, "center"),
                    3: (fmt, color_range, None, None, None, location)})
                self.assertEqual(audit.calibration(None, 2, None), ("-", 0, [None, None]))
            decode.assert_not_called()

    def test_mjpeg_swatch_pages_preserve_sampling_and_chroma(self):
        from io import BytesIO
        from PIL import Image, JpegImagePlugin

        def capture(args, *, stdin, check):
            self.assertEqual(args[args.index("-c:v")+1], "copy")
            self.assertTrue(check)
            packets.append(stdin.read())

        for sx, sy, sampling in ((2, 2, 2), (2, 1, 1), (1, 1, 0)):
            cells = (2*sx-1)*(2*sy-1)
            codes = np.full((2, 24, 56, 1+2*cells), 128, dtype=np.uint8)
            codes[..., 0] = 253
            codes[0, ..., 1+cells:] = 127
            codes[1, ..., 1+cells:] = 129
            packets = []

            with patch.object(audit.subprocess, "run", side_effect=capture):
                audit.mjpeg_ramp(Path("ramp.mp4"), codes, sx, sy, [])
            first, second = packets[0].split(b"\xff\xd9\xff\xd8")
            for data, cr in ((first+b"\xff\xd9", 127), (b"\xff\xd8"+second, 129)):
                with Image.open(BytesIO(data)) as image:
                    self.assertEqual(JpegImagePlugin.get_sampling(image), sampling)
                    image.draft("YCbCr", image.size)
                    self.assertEqual(image.getpixel((4, 4)), (253, 128, cr))

    def test_calibration_blocks_keep_coded_neighbors(self):
        rng = np.random.default_rng(38)
        width, height = 513, 273
        for sx, sy in ((2, 2), (2, 1), (1, 1)):
            cw, ch = (width+sx-1)//sx, (height+sy-1)//sy
            raw = rng.integers(0, 1024, width*height+2*cw*ch, dtype="<u2")
            bounds = 1, 1, width-1, height-1
            blocks = list(audit.calibration_blocks(raw, width, height, sx, sy, bounds))
            self.assertEqual(len(blocks), 2)
            values = np.concatenate([colors[index] for colors, index, _ in blocks])
            phase = np.concatenate([phase for _, _, phase in blocks])
            chroma = raw[width*height:].reshape(2, ch, cw)
            for y in (1, 256, 257, height-1):
                for x in (1, 2, width-1):
                    yy = np.clip(y//sy+np.arange(1-sy, sy), 0, ch-1)
                    xx = np.clip(x//sx+np.arange(1-sx, sx), 0, cw-1)
                    expected = np.r_[raw[y*width+x], chroma[:, yy[:, None], xx].ravel()]
                    np.testing.assert_array_equal(values[y-1, x-1], expected)
                    self.assertEqual(phase[y-1, x-1], y % sy*2+x % sx)

    def test_presentation_sampling(self):
        from visual_sampling import sample
        self.assertEqual(sample([0, 600000, 1500000], 2000000, False),
                         ([0, 1, 1, 2, 2], [0, 600000, 600000, 1500000, 1500000]))
        self.assertEqual(sample([0, 500000, 1500000], 2000000, False)[0], [0, 1, 2])
        self.assertEqual(sample(list(range(8)), 2500000, True)[0], [0, 2, 4, 5, 7])
        with self.assertRaises(ValueError):
            sample([0, 10, 9], 100, True)

    def test_quantized_clock_preserves_distinct_presentations(self):
        from visual_edits import timeline
        from visual_sampling import interval
        for ticks in ([0, 0, 1], [0, 2, 1]):
            with self.assertRaisesRegex(ValueError, "invalid presentation clock"):
                timeline(ticks, Fraction(1, 3000000), 1, [])
        ids, pts, duration = timeline([0, 1, 3], Fraction(1, 3000000), 1, [])
        self.assertEqual((ids, pts), ([0, 1, 2], [0, 0, 1]))
        for paired in (True, False):
            self.assertEqual(interval(pts, duration, paired, 0, 1), ([0, 1], [0, 0]))
            self.assertEqual(interval(pts, duration, paired, 1, 2), ([2], [1]))

    def test_display_budget(self):
        from visual_sampling import probe
        clock = (range(5), list(range(0, 5000000, 1000000)), 5000000)
        for sar, slots in (("1:1", [0, 1, 1, 2, 2, 3, 3, 4, 4]), ("2:1", list(range(5)))):
            stream = dict(width=1920, height=2160, duration="5", sample_aspect_ratio=sar)
            with patch("visual_sampling.probe_data", return_value=(stream, clock)):
                self.assertEqual(probe("test", False)[0], slots)
                self.assertEqual(probe("test", True)[0], list(range(5)))

    def test_clean_aperture_budget(self):
        from visual_sampling import display_size, probe
        crop = dict(crop_top=8, crop_bottom=8, crop_left=14, crop_right=2)
        rotate = (0, 65536, -65536, 0)
        stream = dict(width=96, height=64, sample_aspect_ratio="3:2", track_transform=rotate, side_data_list=[crop])
        self.assertEqual(display_size(stream), (48, 120))
        # FFprobe's integral margins cannot preserve fractional clap edges.
        stream["clean_aperture"] = (Fraction(159, 2), 48, 6, 0)
        self.assertEqual(display_size(stream), (48, 119))
        for invalid in ((80, 48, 9, 0), (80, 48, 0, -9), (0, 48, 0, 0)):
            with self.assertRaisesRegex(ValueError, "media_invalid"):
                display_size(dict(stream, clean_aperture=invalid))
        with self.assertRaisesRegex(ValueError, "media_limit"):
            display_size(dict(stream, width=8193))

        clock = (range(5), list(range(0, 5000000, 1000000)), 5000000)
        stream = dict(width=3840, height=2160, clean_aperture=(1920, 1080, 0, 0))
        with patch("visual_sampling.probe_data", return_value=(stream, clock)):
            self.assertEqual(probe("test", False)[0], [0, 1, 1, 2, 2, 3, 3, 4, 4])

    def test_exact_display_rounding(self):
        from visual_sampling import display_size
        stream = dict(width=160, height=128, clean_aperture=(Fraction(801, 10), 96, 0, 0))
        for factor in (1, 3, 6, 10000000):
            stream["sample_aspect_ratio"] = f"{265*factor}:{267*factor}"
            self.assertEqual(display_size(stream), (80, 96))
        stream["track_transform"] = (0, 65536, -65536, 0)
        self.assertEqual(display_size(stream), (96, 80))
        stream["sample_aspect_ratio"] = "2649999999:2670000000"
        self.assertEqual(display_size(stream), (96, 79))

    def test_rounded_display_bounds(self):
        from visual_sampling import display_size
        # The exact display fits, but rounding either axis can exceed a limit.
        for w, h, code in ((1.45, 90, "media_invalid"), (90, 1.45, "media_invalid"),
                           (4159.6, 4032.6, "media_limit"), (4032.6, 4159.6, "media_limit")):
            matrix = (round(w*512), 0, 0, round(h*512))
            with self.assertRaisesRegex(ValueError, code):
                display_size(dict(width=128, height=128, track_transform=matrix))
        self.assertEqual(display_size(dict(width=4096, height=4096)), (4096, 4096))
        self.assertEqual(display_size(dict(width=64, height=1)), (64, 1))

    def test_transform_bounds(self):
        from visual_sampling import display_size

        def size(matrix, sar="1:1"):
            return display_size(dict(width=128, height=64, sample_aspect_ratio=sar,
                                     track_transform=matrix))

        self.assertEqual(size((46340, -46340, 46340, 46340)), (136, 136))
        self.assertEqual(size((0, 65536, -65536, 0), "3:2"), (64, 192))
        self.assertEqual(size((-65536, 0, 32768, 65536)), (160, 64))
        with self.assertRaisesRegex(ValueError, "singular"):
            size((65536, 65536, -65536, -65536))

    def test_platform_aspect_uses_consistent_track_descriptions(self):
        from visual_sampling import platform_aspect
        with patch("sys.platform", "darwin"), patch("subprocess.check_output") as read:
            read.return_value = "3/2\n6/4\n"
            self.assertEqual(platform_aspect("clip.mov", 7), Fraction(3, 2))
            self.assertEqual(read.call_args.args[0][-2:], ["clip.mov", "7"])
            for output in ("", "1/1\n3/2", "0/1", "1/0", "invalid"):
                read.return_value = output
                with self.assertRaisesRegex(ValueError, "media_invalid"):
                    platform_aspect("clip.mov", 7)
        with patch("sys.platform", "linux"), patch("subprocess.check_output") as read:
            self.assertEqual(platform_aspect("clip.mov", 7), 1)
            read.assert_not_called()

    def test_probe_uses_format_spacing_without_pixel_decode(self):
        from visual_sampling import display_size, probe_data
        packets = dict(streams=[dict(nb_read_packets="2")])
        geometry = ((176, 144), None, None, (65536, 0, 0, 65536), (176 << 16, 144 << 16))
        for codec in ("h263", "dpx", "tiff", "png", "mpeg1video", "mjpeg", "h264"):
            stream = dict(id="0x7", codec_name=codec, time_base="1/25", sample_aspect_ratio="12:11")
            clock = dict(frames=[dict(pts=0), dict(pts=1)], streams=[stream])
            with (patch("visual_sampling.ffprobe", side_effect=[packets, clock]),
                  patch("visual_sampling.sample_geometry", return_value=geometry),
                  patch("visual_sampling.read_edits", return_value=(Fraction(2, 25), [])),
                  patch("visual_sampling.fragment_clock", return_value=([0, 1], 0)),
                  patch("visual_sampling.platform_aspect", return_value=Fraction(1)) as spacing):
                size = display_size(probe_data("clip.mov")[0])
                if codec == "h264":
                    spacing.assert_not_called()
                    self.assertEqual(size, (192, 144))
                else:
                    spacing.assert_called_once_with("clip.mov", 7)
                    self.assertEqual(size, (176, 144))

    def test_probe_partial_clock(self):
        from subprocess import CompletedProcess
        from visual_sampling import probe_data
        for status, errors in ((0, b"partial file"), (1, b"")):
            partial = CompletedProcess([], status, b'{"frames":[{"pts_time":"0"}]}', errors)
            with patch("subprocess.run", return_value=partial), self.assertRaisesRegex(ValueError, "media_invalid"):
                probe_data("broken.mp4")

    @patch("visual_sampling.sample_geometry",
           return_value=((160, 128), None, None, (65536, 0, 0, 65536), (160 << 16, 128 << 16)))
    def test_probe_counts_before_edits(self, geometry):
        from visual_sampling import probe_data
        packets = dict(streams=[dict(nb_frames="6", nb_read_packets="6")])
        stream = dict(id="0x2", time_base="1/10", width=160, height=128)
        clock = dict(frames=[dict(pts=i) for i in range(6)], streams=[stream])
        with (patch("visual_sampling.ffprobe", side_effect=[packets, clock]) as read,
              patch("visual_sampling.fragment_clock", side_effect=lambda path, track, ticks: (ticks, 0)),
              patch("visual_sampling.read_edits", return_value=(Fraction(1, 5), [(Fraction(1, 5), 2, 1)])) as edits):
            self.assertEqual(probe_data("edited.mov"), (stream, ([2, 3], [0, 100000], 200000)))
            edits.assert_called_once_with("edited.mov", 2)
            geometry.assert_called_once_with("edited.mov", 2)
            for call in read.call_args_list:
                self.assertIn("-ignore_editlist", call.args)
        packets["streams"][0]["nb_read_packets"] = "5"
        with patch("visual_sampling.ffprobe", return_value=packets), self.assertRaisesRegex(ValueError, "incomplete"):
            probe_data("cut.mov")

        for declared, total, initial in ((2, 6, 0), (3, 6, 2), (2, 7, 2), (7, 7, 2)):
            packets = dict(streams=[dict(nb_frames=str(declared), nb_read_packets=str(total))])
            with (patch("visual_sampling.ffprobe", side_effect=[packets, clock]),
                  patch("visual_sampling.fragment_clock", return_value=(list(range(6)), initial)),
                  patch("visual_sampling.read_edits", return_value=(1, [])),
                  self.assertRaisesRegex(ValueError, "incomplete")):
                probe_data("bad-count.mp4")

    def test_reference_checks_selected_source_rasters(self):
        from visual_sampling import probe_data
        packets = dict(streams=[dict(nb_read_packets="3")])
        frames = [dict(pts=i, width=w, height=64) for i, w in enumerate((96, 64, 64))]
        clock = dict(frames=frames, streams=[dict(id="1", time_base="1/1")])
        with (patch("visual_sampling.ffprobe", side_effect=[packets, clock]*3),
              patch("visual_sampling.sample_geometry",
                    return_value=((64, 64), None, None, (65536, 0, 0, 65536), (64 << 16, 64 << 16))),
              patch("visual_sampling.read_edits", return_value=(2, [(2, 1, 1)])),
              patch("visual_sampling.fragment_clock", return_value=([0, 1, 2], 0))):
            stream, selected = probe_data("edited.mov", check_rasters=True)
            self.assertEqual(selected[0], [1, 2])
            self.assertTrue(stream["changing_rasters"])
            frames[1]["height"] = 96
            self.assertEqual(probe_data("edited.mov")[1][0], [1, 2])
            with self.assertRaisesRegex(ValueError, "wrong decoded raster at source frame 1"):
                probe_data("edited.mov", check_rasters=True)

    def test_hidden_format_changes_preserve_selected_layouts(self):
        from visual_sampling import probe_data
        packets = dict(streams=[dict(nb_read_packets="4")])
        for field, value in (("pix_fmt", "yuv420p10le"), ("pix_fmt", "yuv444p"),
                             ("color_range", "pc"), ("color_space", "bt709"), ("width", 96)):
            frames = [dict(pts=i, width=64, height=64, pix_fmt="yuv420p") for i in range(4)]
            frames[-1][field] = value
            clock = dict(frames=frames, streams=[dict(id="1", time_base="1/1", codec_name="h264")])
            with (patch("visual_sampling.ffprobe", side_effect=[packets, clock]),
                  patch("visual_sampling.sample_geometry",
                        return_value=((64, 64), None, None, (65536, 0, 0, 65536), (64 << 16, 64 << 16))),
                  patch("visual_sampling.read_edits", return_value=(2, [(2, 1, 1)])),
                  patch("visual_sampling.fragment_clock", return_value=([0, 1, 2, 3], 0))):
                stream, (indexes, _, _) = probe_data("edited.mp4", check_rasters=True)
                self.assertTrue(stream["changing_rasters"])
                self.assertEqual(indexes, [1, 2])
                self.assertEqual(stream["source_formats"], dict.fromkeys(indexes, ("yuv420p",)+(None,)*5))

    def test_video_modes_share_frames(self):
        from PIL import Image
        patches = np.ones((4, 2, 16, 16, 3), dtype=np.float32)
        actual = dict(grid=[[0, 1, 1]], patches=patches, slots=[0, 1])
        seen = {}
        with patch("PIL.Image.open", side_effect=lambda p: Image.new("RGB", (32, 32), "white")):
            audit.verify_pixels(actual, Path("."), iter([0, 1]), seen)
            patches[0, 0, 0, 0, 0] = audit.normalized_bytes()[254]
            audit.verify_pixels(actual, Path("."), iter([0, 1]))
            with self.assertRaisesRegex(ValueError, "repeated frame"):
                audit.verify_pixels(actual, Path("."), iter([0, 1]), seen)

    def test_repeated_source_across_edits(self):
        from PIL import Image
        patches = np.ones((4, 2, 16, 16, 3), dtype=np.float32)
        actual = dict(grid=[[0, 1, 1]], patches=patches, slots=[5, 5])
        patches[0, 1, 0, 0, 0] = audit.normalized_bytes()[254]
        with patch("PIL.Image.open", side_effect=lambda p: Image.new("RGB", (32, 32), "white")):
            with self.assertRaisesRegex(ValueError, "repeated frame 5"):
                audit.verify_pixels(actual, Path("."), iter([0, 1]))

    def test_repeated_feature_segments(self):
        seen = {}
        group = dict(grid=[[17, 1, 2]], patches=np.ones((8, 3)), features=np.ones((2, 3)))
        audit.check_features(group, seen)
        repeated = dict(grid=[[17, 1, 2], [21, 1, 2]], patches=np.ones((16, 3)), features=np.ones((4, 3)))
        audit.check_features(repeated, seen)
        repeated["features"][2, 0] = 0.
        with self.assertRaisesRegex(ValueError, "identical patches"):
            audit.check_features(repeated, seen)
        repeated["grid"][1] = [21, 2, 1]
        audit.check_features(repeated, seen)

    def test_interval_clock(self):
        from visual_sampling import interval
        pts = [100000, 800000, 1700000, 3000000]
        self.assertEqual(interval(pts, 4000000, False, 800000, 3000000),
                         ([1, 2, 2], [800000, 1700000, 1700000]))
        for start, end in ((0, 100000), (5, 5), (0, 5000000)):
            with self.assertRaises(ValueError):
                interval(pts, 4000000, True, start, end)

    def test_discrete(self):
        audit.compare(self.base, self.base, self.limits)
        for key in audit.DISCRETE:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(self.base, self.base | {key: np.array([0])}, self.limits)

    def test_discrete_types(self):
        for key in set(audit.DISCRETE) - {"stop"}:
            for wrong in (True, 1.0):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    audit.compare(self.base, self.base | {key: np.array([wrong])}, self.limits)

    def test_stage_contract(self):
        for stage in audit.STAGES:
            for field in ("max_abs", "rmse"):
                for bad in (-1., True, float("nan"), float("inf"), "1", None):
                    limits = self.limits[stage].copy()
                    if bad is None:
                        del limits[field]
                    else:
                        limits[field] = bad
                    with self.subTest(stage=stage, field=field, bad=bad), self.assertRaises((ValueError, KeyError)):
                        audit.compare(self.base, self.base, self.limits | {stage: limits})
                limits = dict(max_abs=10., rmse=10.)
                limits[field] = .1
                with self.assertRaises(ValueError):
                    audit.compare(self.base, self.base | {stage: self.base[stage]+1}, self.limits | {stage: limits})
            for data in (np.ones((2, 1)), np.array([1., np.nan]), np.array([1., np.inf])):
                with self.assertRaises(ValueError):
                    audit.compare(self.base | {stage: data}, self.base, self.limits)

    def test_teacher_history(self):
        self.assertEqual(audit.teacher_tokens({"tokens": [0, 248319]}), [0, 248319])
        for tokens in ([], [1]*33, [True], [-1], [1.0], [248320], "1", None):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                audit.teacher_tokens({"tokens": tokens})

    def test_ocr_targets(self):
        from unittest.mock import Mock
        fixture = Mock()
        fixture.read_text.return_value = '["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"]'
        self.assertEqual(audit.expected_codes(fixture, "image"), ["KS1"])
        self.assertEqual(audit.expected_codes(fixture, "frames"), ["KS1", "KS2", "KS3"])
        for case in ("video", "paired"):
            self.assertEqual(audit.expected_codes(fixture, case), ["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"])

    def test_presentation_duration(self):
        from visual_sampling import probe
        # The movie timeline includes the final frame beyond stream duration.
        data = (dict(width=64, height=64), (range(4), [0, 100000, 200000, 500000], 600000))
        with patch("visual_sampling.probe_data", return_value=data):
            self.assertEqual(probe("test", True, 100000), ([1, 2, 3], [100000, 200000, 500000]))
            self.assertEqual(probe("test", True, 100000, 500000), ([1, 2], [100000, 200000]))

    def test_checkpoint(self):
        rows = [["base.safetensors", 123, "a"*64], ["dflash2/draft.safetensors", 10, "b"*64]]
        audit.check_weights(rows, {"base.safetensors": "a"*64})
        for wrong in ({}, {"base.safetensors": "b"*64}, {"draft.safetensors": "a"*64}):
            with self.assertRaises(ValueError):
                audit.check_weights(rows, wrong)

    def test_file_manifest(self):
        shard = ["base.safetensors", 123, "a"*64]
        reference = {shard[0]: shard[2]}
        audit.check_weights([shard], reference, {shard[0]: 123})
        for size in (124, 123.0, False):
            with self.assertRaises(ValueError):
                audit.check_weights([shard], reference, {shard[0]: size})
        for size, digest in [(False, "b"*64), (-1, "b"*64), (1, None), (1, "bad")]:
            with self.assertRaises(ValueError):
                audit.weight_shards([shard, ["config.json", size, digest]])

    def test_visual_profiles(self):
        from visual_profiles import check_profile
        for bits in (4, 8):
            quant = dict(bits=bits, group_size=64)
            specs = {"lm_head": (6 if bits == 4 else 8, 64), "mlp.switch_mlp.up_proj": (bits, 64),
                     "mlp.shared_expert.up_proj": (8, 128), "mlp.shared_expert_gate": (8, 64),
                     "ple.ngram_embedding.shards.0": (bits, 32)}
            names = ["language_model."+name+".scales" for name in specs]
            for name, (width, group) in specs.items():
                quant["language_model."+name] = dict(bits=width, group_size=group)
            check_profile(dict(quantization=quant), names, bits)
            for wrong in (float(bits), 12-bits):
                with self.assertRaises(ValueError):
                    check_profile(dict(quantization=quant | dict(bits=wrong)), names, bits)
            for name in specs:
                key = "language_model."+name
                for change in (dict(bits=5), dict(group_size=16), dict(mode="nf4")):
                    bad = quant | {key: quant[key] | change}
                    with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                        check_profile(dict(quantization=quant, quantization_config=bad), names, bits)

    def test_duplicate_manifest(self):
        with self.assertRaises(ValueError):
            json.loads('{"weights":{"x":1,"x":2}}', object_pairs_hook=audit.unique_fields)
        valid = ["m.safetensors", 100, "a"*64]
        ref = {valid[0]: valid[2]}
        for bad in (valid, [valid[0], 99, "b"*64], ["./m.safetensors", 100, valid[2]],
                    ["other.safetensors", True, valid[2]]):
            with self.assertRaises(ValueError):
                audit.check_weights([bad, valid], ref)

    def test_codes_only(self):
        for answer in ("KS1, KS2", "KS1\nKS2", "KS1、KS2"):
            self.assertTrue(audit.score(answer, ["KS1", "KS2"])["codes_only"])
        for answer in ("KS1 KS2 plus text", "KS1 KS2 12", "答案 KS1 KS2"):
            result = audit.score(answer, ["KS1", "KS2"])
            self.assertTrue(result["passed"])
            self.assertFalse(result["codes_only"])

    def test_output_and_chat_stop(self):
        pieces = {1: b"KS", 2: b"1", 3: b"\xe3", 4: b"\x80\x81"}
        for eos in (248044, 248046):
            info = dict(tokens=[1, 2, 3, 4, eos], output="KS1、", stop="stop")
            self.assertEqual(audit.answer(info, pieces), "KS1、")
            for change in (dict(output="KS1"), dict(stop="length"), dict(tokens=[1, eos, 2, eos]),
                           dict(tokens=[1, 2, 3, 4], stop="length"), dict(tokens=[248056, eos])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit.answer(info | change, pieces)
        full = dict(tokens=[2]*32, output="1"*32, stop="length")
        self.assertEqual(audit.answer(full, pieces), full["output"])
        at_limit = dict(tokens=[2]*31+[248046], output="1"*31, stop="stop")
        self.assertEqual(audit.answer(at_limit, pieces), at_limit["output"])
        with self.assertRaises(ValueError):
            audit.answer(full | {"stop": "stop"}, pieces)

    def image_export(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "image"
        root.mkdir()
        for i in range(1, 4):
            audit.render_code(f"KS{i}").save(root.parent / f"{i}.png")
        ids = audit.HEADER + [248053, 248056, 248054] + audit.QUESTION
        info = dict(case="image", input=len(ids), tokens=[42, 248046], stop="stop", output="KS1",
                    frames=0, videos=[], grid=[[17, 1, 1]], delta=0, visual_tokens=1,
                    prefill_ends=[len(ids)-2, len(ids)-1])
        np.array(ids, "<u4").tofile(root / "prompt.u32")
        rows = np.zeros((2, 248320), "<f4")
        rows[[0, 1], info["tokens"]] = 1
        rows.tofile(root / "output.f32")
        np.zeros(4*2*16*16*3, "<u2").tofile(root / "0.bf16")
        np.zeros(2048, "<f4").tofile(root / "0.f32")
        return root, info

    def test_ocr_audit_binds_answer_to_logits(self):
        root, info = self.image_export()
        expected = root.parent / "expected.json"
        expected.write_text(json.dumps(["KS1", "KS2", "KS3"]))
        (root / "manifest.json").write_text(json.dumps(info))
        with patch.object(audit, "vocabulary", return_value={42: b"KS2"}):
            with self.assertRaisesRegex(ValueError, "answer differs"):
                audit.audit(root.parent, expected)

    def test_pinned_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiktoken.model"
            path.write_bytes(b"S1M= 39111\nMQ== 16\n")
            with patch.object(audit, "VOCAB_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()):
                self.assertEqual(audit.vocabulary(path), {39111: b"KS", 16: b"1"})
                path.write_bytes(b"S1M= 39112\nMQ== 16\n")
                with self.assertRaises(ValueError):
                    audit.vocabulary(path)

    def test_export_file_extents(self):
        root, info = self.image_export()
        audit.arrays(root, info)
        for path in root.iterdir():
            original = path.read_bytes()
            for length in (-1, 1, 2, 3, 4):
                with self.subTest(file=path.name, length=length), self.assertRaises(ValueError):
                    path.write_bytes(original[:-1] if length < 0 else original+bytes(length))
                    audit.arrays(root, info)
            path.write_bytes(original)

    def test_export_integer_types_and_partition(self):
        info = dict(case="video", input=20, frames=1, visual_tokens=1, delta=0,
                    grid=[[1, 1, 1]], videos=[dict(slots=[0], times_us=[0])])
        audit.check_metadata(info)  # legacy contiguous P-1
        audit.check_metadata(info | dict(prefill_ends=[18, 19]))
        for ends in ([], None, "19", [0, 19], [19, 19], [18, 17, 19], [20], [18], [True, 19], [19.0]):
            with self.subTest(ends=ends), self.assertRaises(ValueError):
                audit.check_metadata(info | dict(prefill_ends=ends))
        for value in (True, 1.0):
            for key in ("input", "frames", "visual_tokens", "delta"):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    audit.check_metadata(info | {key: value})
            for index in range(3):
                grid = [1, 1, 1]
                grid[index] = value
                with self.assertRaises(ValueError):
                    audit.check_metadata(info | {"grid": [grid]})
            for key in ("slots", "times_us"):
                with self.assertRaises(ValueError):
                    audit.check_metadata(info | {"videos": [info["videos"][0] | {key: [value]}]})

    def test_duplicate_archive_members(self):
        import io
        import warnings
        import zipfile
        for key in audit.DISCRETE + audit.STAGES:
            data = io.BytesIO()
            np.savez(data, **{key: np.array([1])})
            data.seek(0)
            with np.load(data, allow_pickle=False) as ref:
                audit.check_archive(ref)
            with zipfile.ZipFile(data, "a") as archive, warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                archive.writestr(key+".npy", archive.read(key+".npy"))
            data.seek(0)
            with self.subTest(key=key), np.load(data, allow_pickle=False) as ref, self.assertRaises(ValueError):
                audit.check_archive(ref)

    def test_vision_index(self):
        from unittest.mock import MagicMock
        a, b = "a.safetensors", "b.safetensors"
        x, y = "model.visual.x", "model.visual.y"
        weights = {x: a, y: b, "language": b}
        contents = {a: [x], b: [y, "language"]}

        tensors = {x: MagicMock(dtype="bf16"), y: MagicMock(dtype="bf16")}

        def opener(path, framework):
            shard = MagicMock()
            shard.__enter__.return_value = shard
            shard.keys.return_value = contents[path.name]
            shard.get_tensor.side_effect = tensors.__getitem__
            return shard

        def load(index):
            return audit.visual_tensors(Path("."), index, opener, "bf16")

        self.assertEqual(load(weights), {"x": tensors[x], "y": tensors[y]})
        with patch.object(tensors[y], "dtype", "float32"), self.assertRaisesRegex(ValueError, "BF16"):
            load(weights)
        for index in ({y: b, "language": a}, weights | {x: b}, weights | {"model.visual.z": b},
                      weights | {x: "../a.safetensors"}, weights | {x: None}):
            with self.subTest(index=index), self.assertRaises(ValueError):
                load(index)
        contents[b].append(x)
        with self.assertRaises(ValueError):
            load(weights)

    def test_export_scope(self):
        rows = [["a.safetensors", 1, "a"*64]]
        config = "mode=native kv=bf16 rows=8 prefill=2048 overlap=0 ram=0 disk=0 feature_ram=0 feature_disk=0"
        info = dict(run="export", source="cold", config=config, weights=rows)
        self.assertEqual(audit.export_identity(info), (config, rows))
        audit.export_identity(info | dict(config=config.replace("bf16", "int8")))
        changed = [[rows[0][0], 2, rows[0][2]]]
        self.assertNotEqual(audit.export_identity(info), audit.export_identity(info | dict(weights=changed)))
        for field in ("rows=16", "prefill=2049", "prefill=1", "overlap=1", "rows=99999999999999999999"):
            wrong = re.sub(field.split("=")[0]+r"=\d+", field, config)
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.export_identity(info | dict(config=wrong))
        for change in (dict(run="other"), dict(source="ssd"), dict(weights=[]),
                       dict(config=config.replace("native", "mtp")), dict(config=config.replace("ram=0", "ram=1"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.export_identity(info | change)
        with self.assertRaises(ValueError):
            audit.check_weights(rows, {"a.safetensors": "b"*64})

    def test_content_measurement_and_acceptance(self):
        root, info = self.image_export()
        expected = root.parent / "expected.json"
        expected.write_text(json.dumps(["KS1", "KS2", "KS3"]))
        info.update(run="export", source="cold", weights=[["a.safetensors", 1, "a"*64]],
                    config="mode=native kv=bf16 rows=8 prefill=2048 overlap=0 ram=0 disk=0 feature_ram=0 feature_disk=0")
        (root / "manifest.json").write_text(json.dumps(info))
        reference = root.parent / "reference"
        reference.mkdir()
        actual = audit.arrays(root, info)
        pins = dict(dtype="bfloat16", transformers="1", processor="2", snapshot="3")
        meta = dict(versions=pins, weights={"a.safetensors": "b"*64}, limits={"image": self.limits})
        with (patch.object(audit, "CASES", ("image",)), patch.object(audit, "verify_pixels"),
              patch.object(audit, "expected_codes", return_value=["KS1"]),
              patch.object(audit, "vocabulary", return_value={42: b"KS1"}), patch("builtins.print")):
            audit.audit(root.parent, expected)
            with self.assertRaises(FileNotFoundError):
                audit.audit(root.parent, expected, check_matrix=True)
            for vision in (True, False):
                fields = audit.VISION + audit.STAGES[:2] if vision else audit.DISCRETE + audit.STAGES
                np.savez(reference / "image.npz", **{key: actual[key] for key in fields})
                meta["vision_only"] = vision
                (reference / "manifest.json").write_text(json.dumps(meta))
                if not vision:
                    with self.assertRaisesRegex(ValueError, "different checkpoint"):
                        audit.audit(root.parent, expected, reference, pins)
                    meta["weights"] = {"a.safetensors": "a"*64}
                    (reference / "manifest.json").write_text(json.dumps(meta))
                audit.audit(root.parent, expected, reference, pins, vision)
            for sizes in (None, {}, {"a.safetensors": 2}):
                (reference / "manifest.json").write_text(json.dumps(meta | dict(weight_sizes=sizes)))
                with self.assertRaisesRegex(ValueError, "shard sizes"):
                    audit.audit(root.parent, expected, reference, pins)

    def test_media_and_assistant_markers(self):
        root, info = self.image_export()
        prompt = root / "prompt.u32"
        ids = np.fromfile(prompt, "<u4")
        audit.arrays(root, info)
        for index, value in [(0, 248056), (0, 248057), (17, 248057)] + [
                (i, 42) for i in range(len(ids))]:
            altered = ids.copy()
            altered[index] = value
            altered.tofile(prompt)
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                audit.arrays(root, info)

    def test_video_outer_markers(self):
        root, info = self.image_export()
        root = root.rename(root.parent / "video")
        ids = audit.HEADER + [248053, 27, 15, 13, 20, 6283, 29, 248053, 248057, 248054, 248054] + audit.QUESTION
        info.update(case="video", input=len(ids), frames=2, grid=[[24, 1, 1]],
                    videos=[dict(slots=[0, 1], times_us=[0, 1000000])], prefill_ends=[len(ids)-1])
        for index in (None, *range(16, 27)):
            altered = ids.copy()
            if index is not None:
                altered[index] = 42
            np.array(altered, "<u4").tofile(root / "prompt.u32")
            if index is None:
                audit.arrays(root, info)
            else:
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, "OCR prompt"):
                    audit.arrays(root, info)

    def test_ocr_controls(self):
        pieces = {39111: b"KS", 16: b"1"}
        self.assertEqual(audit.completion([39111, 16, 248046], pieces), ("KS1", "stop"))
        for token in (248045, 248053, 248056, 248068, 248069, 248044, 248046):
            with self.subTest(token=token), self.assertRaises(ValueError):
                audit.completion([39111, token, 16, 248046], pieces)

    def test_alpha_audit_layers(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            png = root / "1.png"
            stream = dict(width=32, height=32)
            patches = np.ones((4, 2, 16, 16, 3), dtype=np.float32)
            actual = dict(grid=[[0, 1, 1]], patches=patches, slots=[0])

            def decode(args, check):
                Image.new("RGBA", (32, 32), (0, 0, 0, 0)).save(args[-1].parent / "1.png")

            with (patch("subprocess.run", decode),
                  patch.object(audit, "probe_data", return_value=(stream, ([0], [], 0)))):
                Image.new("RGB", (32, 32), "black").save(png)
                with self.assertRaisesRegex(ValueError, "clip frame"):
                    audit.verify_clip(root, 1)
                with self.assertRaisesRegex(ValueError, "wrong decoded frame"):
                    audit.verify_pixels(actual, root, iter([0, 0]))
                Image.new("RGB", (32, 32), "white").save(png)
                audit.verify_clip(root, 1)
                audit.verify_pixels(actual, root, iter([0, 0]))
                patches.fill(-1)
                with self.assertRaisesRegex(ValueError, "wrong decoded frame"):
                    audit.verify_pixels(actual, root, iter([0, 0]))
        for alpha in (0, 128, 255):
            image = Image.new("RGBA", (1, 1), (255, 0, 0, alpha))
            self.assertEqual(audit.visible_rgb(image).getpixel((0, 0)), (255, 255-alpha, 255-alpha))

    def test_packed_gray_keys_use_original_depth(self):
        from io import BytesIO
        from PIL import Image
        import zlib

        def chunk(kind, data):
            return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))

        for depth in (1, 2, 4):
            count = 1 << depth
            header = struct.pack(">IIBBBBB", count, 1, depth, 0, 0, 0, 0)
            samples = np.arange(count)
            packed = np.packbits((samples[:, None] >> np.arange(depth-1, -1, -1)) & 1)
            for key in samples:
                data = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", header)+chunk(b"tRNS", struct.pack(">H", key))
                        + chunk(b"IDAT", zlib.compress(b"\0"+packed.tobytes()))+chunk(b"IEND", b""))
                with self.subTest(depth=depth, key=key), Image.open(BytesIO(data)) as image:
                    expected = samples*255//(count-1)
                    expected[key] = 255
                    rgb = np.asarray(audit.visible_rgb(image))
                    np.testing.assert_array_equal(rgb[0], expected[:, None].repeat(3, axis=1))

    def test_visible_gray16_keeps_color_key_precision(self):
        from PIL import Image
        image = Image.fromarray(np.array([[0, 257, 33280, 33281, 65535]], dtype=np.uint16))
        image.info["transparency"] = 33281
        rgb = np.asarray(audit.visible_rgb(image))
        np.testing.assert_array_equal(rgb[0, :, 0], [0, 1, 130, 255, 255])

    def test_clip_pixels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, color in enumerate(("black", "white"), 1):
                Image.new("RGB", (32, 32), color).save(root / f"{i}.png")

            frames = [(root / f"{i}.png").read_bytes() for i in (1, 2)]

            def decode(args, check):
                for i in (1, 2):
                    (args[-1].parent / f"{i}.png").write_bytes(frames[i-1])

            stream = dict(width=32, height=32)
            with (patch("subprocess.run", decode),
                  patch.object(audit, "probe_data", return_value=(stream, ([1, 4], [], 0))) as clock):
                audit.verify_clip(root, 2)
                with patch.dict(stream, width=33), self.assertRaisesRegex(ValueError, "wrong decoded raster"):
                    audit.verify_clip(root, 2)
                with self.assertRaisesRegex(ValueError, "frame count"):
                    audit.verify_clip(root, 3)
                (root / "2.png").write_bytes(frames[0])
                with self.assertRaisesRegex(ValueError, "clip frame"):
                    audit.verify_clip(root, 2)
                clock.return_value = (stream, ([4, 1, 4], [], 0))
                for i, source in enumerate((1, 0, 1), 1):
                    (root / f"{i}.png").write_bytes(frames[source])
                audit.verify_clip(root, 3)
                clock.return_value = (stream, ([4, 1, 2], [], 0))
                with self.assertRaisesRegex(ValueError, "decoded frame count"):
                    audit.verify_clip(root, 3)

    def test_npy_extent(self):
        import io
        import zipfile
        for key in audit.DISCRETE + audit.STAGES:
            data = io.BytesIO()
            payload = io.BytesIO()
            np.save(payload, self.base[key])
            with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(key+".npy", payload.getvalue()+b"X")
            data.seek(0)
            with self.subTest(key=key), np.load(data, allow_pickle=False) as ref, self.assertRaises(ValueError):
                audit.check_archive(ref)

    def test_ocr(self):
        target = ["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"]
        self.assertTrue(audit.score(" ".join(target), target)["passed"])
        self.assertTrue(audit.score(" ".join(target[::-1]), target)["reordered"])
        self.assertEqual(audit.score("KS1 KS2 KS3", target)["missing"], target[::2])
        self.assertEqual(audit.score(" ".join(target)+" KS2", target)["extra"], ["KS2"])

    def test_fixture_binding(self):
        from PIL import Image
        codes = ["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, code in enumerate(codes, 1):
                audit.render_code(code).save(root / f"{index}.png")
            audit.verify_codes(root, codes)
            audit.render_code("KS2").save(root / "4.png", transparency=(0, 0, 0))
            with Image.open(root / "4.png") as hidden:
                self.assertEqual(hidden.mode, "RGB")
                self.assertIn("transparency", hidden.info)
            for case in (None, "video", "paired"):
                with self.assertRaisesRegex(ValueError, "frame 4"):
                    audit.verify_codes(root, codes, case)
            audit.verify_codes(root, codes, "frames")
            for wrong in (Image.new("RGB", (448, 192), "white"), audit.render_code("KS1"),
                          audit.render_code("Ks2"), audit.render_code("KS3")):
                wrong.save(root / "4.png")
                audit.verify_codes(root, codes, "frames")
                with self.assertRaisesRegex(ValueError, "frame 4"):
                    audit.verify_codes(root, codes)

    def test_ocr_png_container_and_metadata(self):
        from PIL import Image, ImageCms, PngImagePlugin
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "1.png"
            image = audit.render_code("KS1")

            def reject():
                with self.assertRaisesRegex(ValueError, "frame 1"):
                    audit.verify_codes(root, ["KS1"], "image")

            for fmt in ("BMP", "TIFF", "PPM", "WEBP"):
                image.save(path, format=fmt, lossless=True)
                reject()
            image.save(path, save_all=True, append_images=[Image.new("RGB", image.size, "black")], duration=100)
            reject()
            for orientation in range(1, 9):
                exif = Image.Exif()
                exif[274] = orientation
                image.save(path, exif=exif)
                if orientation == 1:
                    audit.verify_codes(root, ["KS1"], "image")
                else:
                    reject()
            for attr in ("tiff:Orientation='3'", 'tiff:Orientation = "3"', 'tiff:Orientation="&#51;"'):
                info = PngImagePlugin.PngInfo()
                info.add_itxt("XML:com.adobe.xmp",
                              '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
                              '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                              f'<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" {attr}/>'
                              '</rdf:RDF></x:xmpmeta>')
                image.save(path, pnginfo=info)
                reject()
            import zlib
            image.save(path)
            plain = path.read_bytes()
            critical = struct.pack(">I4sI", 0, b"ABCD", zlib.crc32(b"ABCD"))
            for offset in (33, -12):
                path.write_bytes(plain[:offset]+critical+plain[offset:])
                reject()
            image.save(path, exif=exif)
            # A later identity tag must not hide an earlier rotation.
            rotated = path.read_bytes()
            exif[274] = 1
            image.save(path, exif=exif)
            identity = path.read_bytes()
            start = rotated.index(b"eXIf")-4
            end = start+12+int.from_bytes(rotated[start:start+4], "big")
            path.write_bytes(identity[:start]+rotated[start:end]+identity[start:])
            reject()
            # Pillow skips the IDAT checksum during normal pixel loading.
            corrupt = bytearray(identity)
            corrupt[-13] ^= 1
            path.write_bytes(corrupt)
            reject()
            image.save(path, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
            reject()
            for kind, payload in ((b"gAMA", struct.pack(">I", 100000)), (b"cHRM", bytes(32)),
                                  (b"cICP", bytes([1, 8, 0, 1]))):
                info = PngImagePlugin.PngInfo()
                info.add(kind, payload)
                image.save(path, pnginfo=info)
                reject()
            info = PngImagePlugin.PngInfo()
            info.add_text("Comment", "gAMA and iCCP are text here")
            image.save(path, pnginfo=info)
            audit.verify_codes(root, ["KS1"], "image")

    def test_png_palette_and_compressed_stream(self):
        import zlib

        def chunk(kind, data):
            return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "1.png"
            image = audit.render_code("KS1")
            image.save(path)
            src = path.read_bytes()
            head, tail = src[:33], src[-12:]
            raw = b"".join(b"\0"+row.tobytes() for row in np.asarray(image))
            compressed = zlib.compress(raw)
            palette = chunk(b"PLTE", bytes(768))
            start = chunk(b"IDAT", compressed[:5])
            end = chunk(b"IDAT", compressed[5:])
            empty = chunk(b"IDAT", b"")
            path.write_bytes(head+palette+start+empty+end+tail)
            audit.verify_codes(root, ["KS1"])
            for body in (chunk(b"PLTE", b"")+start+end, chunk(b"PLTE", b"x")+start+end,
                         chunk(b"PLTE", bytes(771))+start+end, palette*2+start+end,
                         start+end+palette, start+chunk(b"tEXt", b"Comment\0split")+end,
                         start+end+chunk(b"IDAT", b"junk"), start+end+start+end,
                         chunk(b"IDAT", compressed[:-1]), chunk(b"IDAT", zlib.compress(raw+b"x")),
                         chunk(b"IDAT", compressed[:-1]+bytes([compressed[-1] ^ 1])),
                         chunk(b"IDAT", zlib.compress(raw[:-1])),
                         chunk(b"IDAT", zlib.compress(b"\x05"+raw[1:]))):
                path.write_bytes(head+body+tail)
                with self.assertRaisesRegex(ValueError, "frame 1"):
                    audit.verify_codes(root, ["KS1"])

            # A valid Adam7 image can also split its zlib stream across chunks.
            rgb = np.asarray(image)
            rows = []
            for x, y, dx, dy in ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
                                 (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)):
                rows.extend(b"\0"+row.tobytes() for row in rgb[y::dy, x::dx])
            stream = zlib.compress(b"".join(rows))
            header = chunk(b"IHDR", src[16:28]+b"\1")
            path.write_bytes(src[:8]+header+chunk(b"IDAT", stream[:5])+chunk(b"IDAT", stream[5:])+tail)
            audit.verify_codes(root, ["KS1"])

    def test_chroma_tile_neighbors_and_depth(self):
        for sx, sy in ((2, 2), (2, 1), (1, 1)):
            ny, nx = 2*sy-1, 2*sx-1
            page = np.zeros((24, 56, 1+2*ny*nx), dtype="<u2")
            page[1, 2, 1:] = np.arange(2*ny*nx)+500
            for i, raw in enumerate(audit.chroma_tiles(page, sx, sy)):
                plane = np.frombuffer(raw, dtype="<u2").reshape(192//sy, 448//sx)
                y, x = 12//sy, 20//sx
                expected = (np.arange(ny*nx)+500+i*ny*nx).reshape(ny, nx)
                np.testing.assert_array_equal(plane[y-sy+1:y+sy, x-sx+1:x+sx], expected)
                self.assertEqual(np.count_nonzero(plane), 64//(sx*sy))

    def test_prores_gray_color_and_alpha_use_independent_high_precision_codes(self):
        fmt = ("yuva444p12le", "tv", "bt709", "bt709", "bt709", "left")
        stream = dict(codec_name="prores", width=3, height=1, source_formats={2: fmt})
        raw = np.array([[3728, 3752, 4095], [2048, 2052, 2048],
                        [2048, 2044, 2048], [3587, 3600, 4095]], dtype="<u2")
        probe = stream, ([2, 2], [0, 1], 2)
        with (patch.object(audit, "decode_sources", side_effect=lambda *a, stdout: stdout.write(raw.tobytes())),
              patch.object(audit, "prores_ramp") as encode):
            _, pages, planes, alpha, block = audit.calibration_data(None, 2, Path("."), probe=probe)
            self.assertEqual(pages, 2)
            self.assertEqual(block, 8)
            self.assertIs(planes[0][0], planes[1][0])
            self.assertIs(alpha[0], alpha[1])
            np.testing.assert_array_equal(alpha[0], [[896, 900, 1023]])
            codes = encode.call_args.args[1].reshape(-1, 3, 64)
            np.testing.assert_array_equal(codes[0, :, :3], raw[:3])
            np.testing.assert_array_equal(audit.prores_input(codes[0, :, :3], 1).T,
                                          [[932, 512, 512], [938, 513, 511], [1023, 512, 512]])

    def test_prores_422_preserves_colored_neighbors_and_phase(self):
        fmt = ("yuv422p10le", "tv", None, None, None, None)
        stream = dict(codec_name="prores", width=4, height=1, source_formats={2: fmt})
        raw = np.array([938]*4+[512, 513, 512, 512], dtype="<u2")
        with (patch.object(audit, "decode_sources", side_effect=lambda *a, stdout: stdout.write(raw.tobytes())),
              patch.object(audit, "prores_ramp") as encode):
            _, pages, planes, alpha, block = audit.calibration_data(None, 1, Path("."), probe=(stream, ([2], [0], 1)))
            self.assertEqual(pages, 1)
            self.assertIsNone(alpha)
            indexes = planes[0][0][0]
            self.assertEqual(block, 16)
            np.testing.assert_array_equal(indexes, [0, 1, 2, 3])
            codes = encode.call_args.args[1].reshape(-1, 512)
            np.testing.assert_array_equal(codes[0, 128:152], [512]*9+[513]*15)
            np.testing.assert_array_equal(codes[0, 320:], [512]*192)

    def test_prores_422_crop_keeps_block_origin_and_both_guards(self):
        # The visible region starts mid-block and ends on an odd raster edge.
        raw = np.array([938]*35+list(range(18))+list(range(50, 68)), dtype="<u2")
        values, inverse, phase = next(audit.prores_blocks(
            raw, 35, 1, 2, (13, 0, 22, 1)))
        np.testing.assert_array_equal(phase[0], np.arange(13, 35) % 16)
        keys = values[inverse[0]]
        np.testing.assert_array_equal(keys[0, 128:152], [0]*8+list(range(16)))
        np.testing.assert_array_equal(keys[3, 128:152], list(range(18))+[17]*6)
        np.testing.assert_array_equal(keys[-1, 320:344], list(range(58, 68))+[67]*14)

    def test_prores_422_crop_keeps_vertical_phase_and_partial_bottom_block(self):
        cb = np.arange(9).repeat(8)
        raw = np.concatenate([np.full(16*9, 938), cb, 512+cb]).astype("<u2")
        values, inverse, phase = next(audit.prores_blocks(
            raw, 16, 9, 2, (1, 6, 1, 3)))
        np.testing.assert_array_equal(phase[:, 0], [97, 113, 1])
        keys = values[inverse[:, 0]]
        np.testing.assert_array_equal(keys[0, 128:320:24], np.arange(8))
        np.testing.assert_array_equal(keys[-1, 320::24], [520]*8)

    def test_prores_422_strip_break_does_not_reset_block_position(self):
        width, height = 449, 304
        y, x = np.indices((height, width))
        luma = (x+y) % 1024
        cb = (x[:, ::2]+3*y[:, ::2]) % 1024
        raw = np.concatenate([luma.ravel(), cb.ravel(), (1023-cb).ravel()]).astype("<u2")
        strips = audit.prores_blocks(raw, width, height, 2, (1, 1, 448, 303))
        row = 1
        for values, inverse, phase in strips:
            for offset in (0, len(phase)-1):
                for col in (1, 16, 447):
                    source_row = row+offset
                    key = values[inverse[offset, col-1]]
                    self.assertEqual(phase[offset, col-1], (source_row % 8)*16 + col % 16)
                    self.assertEqual(key[phase[offset, col-1]], luma[source_row, col])
                    cells = key[128:].reshape(2, 8, 24)
                    expected = cb[source_row, col//2]
                    np.testing.assert_array_equal(cells[:, source_row % 8, col//2 % 8+8],
                                                  [expected, 1023-expected])
            row += len(phase)
        self.assertEqual(row, height)

    def test_prores_422_ramp_keeps_the_entire_chroma_row(self):
        page = np.zeros((1, 24, 9, 512), dtype="<u2")
        page[0, 0, 0] = [938]*128+[515, 509]*96+list(range(192))
        page[0, 0, 1] = 999

        def capture(args, *, stdin, check):
            self.assertIn("prores_ks", args)
            self.assertEqual(args[args.index("-quant_mat")+1], "default")
            raw = np.frombuffer(stdin.read(), dtype="<u2")
            y = raw[:448*192].reshape(192, 448)
            cb, cr = raw[448*192:].reshape(2, 192, 224)
            np.testing.assert_array_equal(y[4, :48], [938]*48)
            np.testing.assert_array_equal(cb[4, 8:16], [515, 509]*4)
            np.testing.assert_array_equal(cr[4, :24], np.arange(96, 120))
            np.testing.assert_array_equal(cb[4, 24:48], [999]*24)

        with patch.object(audit.subprocess, "run", side_effect=capture):
            audit.prores_ramp(Path("ramp.mov"), page, 2, [], False)

    def test_prores_422_page_boundary_does_not_split_chroma_blocks(self):
        fmt = ("yuv422p10le", "tv", None, None, None, None)
        stream = dict(codec_name="prores", width=256, height=112, source_formats={0: fmt})
        y = np.minimum(np.arange(224), 216).reshape(14, 16).repeat(8, 0).repeat(16, 1).ravel()
        raw = np.concatenate([y, np.full(y.size//2, 513), np.full(y.size//2, 512)]).astype("<u2")
        with (patch.object(audit, "decode_sources", side_effect=lambda *a, stdout: stdout.write(raw.tobytes())),
              patch.object(audit, "prores_ramp") as encode):
            _, pages, planes, _, _ = audit.calibration_data(None, 1, Path("."), probe=(stream, ([0], [0], 1)))
            self.assertEqual(pages, 2)
            codes = encode.call_args.args[1].reshape(-1, 512)
            indexes = planes[0][0].ravel()
            np.testing.assert_array_equal(codes[indexes//128, indexes % 128], y)
            np.testing.assert_array_equal(indexes[-2:], [216*128+126, 216*128+127])

    def test_prores_444_crop_keeps_luma_and_both_chroma_blocks(self):
        raw = np.arange(3*9*17, dtype="<u2")
        values, inverse, phase = next(audit.prores_blocks(raw, 17, 9, 1, (6, 3, 11, 6)))
        self.assertEqual(values.shape, (6, 192))
        decoded = values.reshape(-1, 3, 64)[inverse, :, phase]
        np.testing.assert_array_equal(decoded, raw.reshape(3, 9, 17)[:, 3:, 6:].transpose(1, 2, 0))
        np.testing.assert_array_equal(values[-1, :64], [152]*64)

    def test_prores_checks_selected_frame_headers_not_encoder_labels(self):
        frame = bytearray(160)
        struct.pack_into(">I4sHH4sHHB", frame, 0, len(frame), b"icpf", 148, 0, b"apl0", 448, 192, 128)
        frame[27] = 3
        frame[28:36] = bytes([4]*8)
        stream = dict(codec_tag_string="apch", width=448, height=192, encoder="other",
                      prores_packets={0: (0, 160), 2: (160, 160)})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.mov"
            for offset in (3, 4, 9, 11, 12, 17, 19, 20, 27, 30):
                changed = frame.copy()
                changed[offset] ^= 128 if offset == 20 else 1
                path.write_bytes(changed+frame)
                self.assertEqual(audit.prores_encoder(path, stream, [2, 2]), ("prores_videotoolbox", "3"))
                self.assertFalse(audit.prores_encoder(path, stream, [2, 0]))
            self.assertFalse(audit.prores_encoder(path, stream, [1]))
            self.assertFalse(audit.prores_encoder(path, dict(stream, codec_tag_string="apcn"), [2]))
            other = frame.copy()
            other[12:16] = b"fmpg"
            path.write_bytes(frame+other)
            self.assertIsNone(audit.prores_encoder(path, stream, [0, 2]))
            self.assertEqual(audit.prores_encoder(path, stream, [2]), ("prores_aw", "3"))
            frame[28:36] = bytes([4, 4, 5, 5, 6, 7, 7, 9])
            path.write_bytes(frame*2)
            self.assertEqual(audit.prores_encoder(path, dict(stream, codec_tag_string="apcn"), [2]),
                             ("prores_videotoolbox", "2"))
            self.assertIsNone(audit.prores_encoder(path, stream, [0]))
            path.write_bytes(frame+frame[:20])
            self.assertFalse(audit.prores_encoder(path, stream, [2]))

    def test_prores_422_encoder_requires_vendor_specific_matrix(self):
        frame = bytearray(160)
        struct.pack_into(">I4sHH4sHHB", frame, 0, len(frame), b"icpf", 148, 0, b"apl0", 448, 192, 0x80)
        frame[27] = 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.mov"
            for tag, profile, weights in (("apco", "0", [4, 7, 9, 11, 13, 14, 63, 63]),
                                          ("apcs", "1", [4, 5, 6, 7, 9, 11, 13, 15]),
                                          ("apcn", "2", [4, 4, 5, 5, 6, 7, 7, 9])):
                stream = dict(codec_tag_string=tag, width=448, height=192,
                              prores_packets={0: (0, 160), 1: (160, 160)})
                frame[28:36] = bytes(weights)
                aw = frame.copy()
                aw[12:16] = b"fmpg"
                if tag == "apco":
                    aw[34] = 15
                path.write_bytes(frame+aw)
                self.assertEqual(audit.prores_encoder(path, stream, [0]), ("prores_videotoolbox", profile))
                self.assertEqual(audit.prores_encoder(path, stream, [1]), ("prores_aw", profile))
                self.assertIsNone(audit.prores_encoder(path, stream, [0, 1]))
                frame[34] = 15
                aw[34] = 63
                path.write_bytes(frame+aw)
                for index in (0, 1):
                    self.assertIsNone(audit.prores_encoder(path, stream, [index]))

    def test_prores_nonperiodic_midpoints_follow_matching_and_inverted_rows(self):
        # Unequal runs cannot match a periodic stripe or checkerboard.
        line = np.array([1, 1, 1, -1, -1, 1, -1, -1])
        signs = np.stack([line, -line]*4)
        target = (938+signs).astype("<u2")
        raw = target.copy()
        raw[[0, 7], 1] = raw[[0, 7], 6] = 938
        candidate, rows = audit.prores_candidates(raw.reshape(1, 64))
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(candidate[0].reshape(8, 8), target)

    def test_prores_422_recovery_checks_each_plane_and_guard_independently(self):
        # The same two-level input is proposed for Y, Cb and Cr. One
        # decoded sample differs in the central Cr tile and left Cb guard.
        page = np.full((24, 9, 512), 512, dtype="<u2")
        page[0, 0, :128] = [938, 930]*64
        page[0, 0, 0] = 936
        page[0, 0, 128:] = [514, 510]*192
        uv = page[0, 0, 128:].reshape(2, 8, 24)
        uv[:, 0, ::8] = 513
        y = np.full((192, 448), 512, dtype="<u2")
        y[:8, 16:32] = page[0, 0, :128].reshape(8, 16)
        chroma = np.full((2, 192, 224), 512, dtype="<u2")
        chroma[:, :8, :24] = uv
        chroma[0, 7, 7] += 1
        chroma[1, 7, 15] -= 1
        with (patch.object(audit.subprocess, "run") as encode,
              patch.object(audit.subprocess, "check_output", return_value=y.tobytes()+chroma.tobytes())):
            out = audit.prores_422_page(page, [], Path("."))
        proposed = np.frombuffer(encode.call_args.kwargs["input"], "<u2")
        self.assertEqual(proposed[16], 938)
        np.testing.assert_array_equal(proposed[448*192:].reshape(2, 192, 224)[:, 0, :24:8], 514)
        restored = np.frombuffer(out, "<u2")
        self.assertEqual(restored[16], 938)
        np.testing.assert_array_equal(restored[448*192:].reshape(2, 192, 224)[:, 0, :24:8],
                                      [[513, 514, 514], [514, 513, 514]])

    def test_prores_422_error_tracks_pages_centers_and_chroma_guards(self):
        codes = np.full((2, 24, 9, 512), 512, dtype="<u2")
        y = np.full((192, 448), 512, dtype="<u2")
        uv = np.full((2, 192, 224), 512, dtype="<u2")
        y[0, 15] = 0  # outside the 16-pixel center
        y[0, 16] -= 3
        uv[0, 0, 6] += 5  # left guard
        uv[1, 191, 8*24+17] -= 7  # right guard of the last block
        uv[1, 191, 8*24+18] = 0
        frame = y.tobytes()+uv.tobytes()
        clean = np.full(448*192*2, 512, dtype="<u2").tobytes()
        expected = np.zeros((2, 216), dtype=int)
        expected[1, 0], expected[1, -1] = 8, 7
        for payload in (clean+frame, clean+frame[:-2], clean+frame+clean):
            with patch.object(audit.subprocess, "run", side_effect=lambda *a, stdout, **kw: stdout.write(payload)):
                if payload == clean+frame:
                    np.testing.assert_array_equal(audit.prores_422_error("ramp", codes), expected)
                else:
                    with self.assertRaises(ValueError):
                        audit.prores_422_error("ramp", codes)

    def test_prores_matrix_uses_coded_dimensions_and_respects_explicit_tags(self):
        for w, h, space, expected in ((704, 576, None, None), (706, 576, None, "bt709"),
                                      (704, 578, None, "bt709"), (1792, 768, "smpte170m", "smpte170m")):
            # FFprobe reports the same frame header regardless of the MOV declaration.
            fmt = ("yuv422p10le", "tv", "smpte170m", None, None, None)
            stream = dict(id="0x7", codec_name="prores", width=w, height=h, source_formats={0: fmt})
            geometry = (448, 192), (0, 0, 448, 192), (1, 0, 0, 1)
            with (self.subTest(w=w, h=h, space=space),
                  patch.object(audit, "prores_matrix", return_value=space) as matrix,
                  patch.object(audit, "display_geometry", return_value=geometry),
                  patch.object(audit, "decode_sources", side_effect=lambda *a, stdout: stdout.write(bytes(w*h*4))),
                  patch.object(audit.subprocess, "run") as encode):
                audit.calibration_data(None, 1, Path("."), probe=(stream, ([0], [0], 1)))
                matrix.assert_called_once_with(None, 7, "smpte170m")
                args = encode.call_args.args[0]
                if expected:
                    self.assertEqual([args[i+1] for i, arg in enumerate(args) if arg == "-colorspace"],
                                     [expected, expected])
                    self.assertEqual(args[args.index("-movflags")+1], "write_colr")
                else:
                    self.assertNotIn("-colorspace", args)
                    self.assertNotIn("-movflags", args)

    def test_prores_dc_prefix_sign_reset_chroma_weights_and_partial_row(self):
        from visual_prores import DC_UNIT, block_means, dc_values

        # First DC is +1, followed by -1, zero (resets sign), then -1.
        y = int("100010" "1001" "10" "010" "0", 2).to_bytes(2, "big")
        cb = int("100011" "1010" "000000", 2).to_bytes(2, "big")
        self.assertEqual(dc_values(y, 4), [1, 0, 0, -1])
        self.assertEqual(dc_values(cb, 2), [-2, -1])
        header = bytearray(156)
        struct.pack_into(">4sH", header, 4, b"icpf", 148)
        struct.pack_into(">HH", header, 16, 16, 12)
        header[20], header[27], header[28], header[92] = 128, 3, 4, 5
        payload = struct.pack(">BBHH", 48, 3, len(y), len(cb))+y+cb
        pic = struct.pack(">BIHBH", 64, 10+len(payload), 1, 48, len(payload))
        packet = header+pic+payload
        struct.pack_into(">I", packet, 0, len(packet))
        dc = block_means(packet, 16, 12)
        np.testing.assert_array_equal(dc[:, 0].astype(int)-512*DC_UNIT, [[12, 0, -30, 0], [0, -12, -15, 0]])
        for damaged in (packet[:-1], packet[:164], packet[:168]+bytes([255, 255])+packet[170:]):
            with self.assertRaises(ValueError):
                block_means(damaged, 16, 12)
        for prefix in (bytes(1), bytes(5)+b"\x80", b"\x01"):
            with self.assertRaises(ValueError):
                dc_values(prefix, 1)

    def test_prores_dc_keeps_distinct_swatches_and_chroma_guards(self):
        # Identical rounded samples can originate from different DC values.
        raw = np.full(48*8*2, 512, dtype="<u2")
        dc = np.arange(12, dtype="<u2").reshape(1, 3, 4)
        values, _, _ = next(audit.prores_blocks(raw, 48, 8, 2, (0, 0, 48, 8), dc))
        self.assertEqual(len(np.unique(values[:, :512], axis=0)), 1)
        self.assertEqual(len(np.unique(values, axis=0)), 3)
        np.testing.assert_array_equal(values[:, 512:], [[0, 1, 2, 2, 6, 3, 3, 7],
                                                        [4, 5, 2, 6, 10, 3, 7, 11],
                                                        [8, 9, 6, 10, 10, 7, 11, 11]])
        page = np.resize(values[:, 512:], (24, 9, 8))
        means = audit.page_means(page)
        np.testing.assert_array_equal(means[2:4], [0, 1])
        np.testing.assert_array_equal(means[24*56:24*56+6], [2, 2, 6, 2, 6, 10])
        np.testing.assert_array_equal(means[24*84:24*84+6], [3, 3, 7, 3, 7, 11])

    def test_prores_flat_half_code_requires_matching_dc_and_samples(self):
        blocks = np.full((24*56*2, 64), 934, dtype="<u2")
        means = np.full(len(blocks), 934*audit.DC_UNIT, dtype="<u2")
        means[:3] -= audit.DC_UNIT//2
        proposed, rows = audit.prores_lt_candidates(blocks, means)
        np.testing.assert_array_equal(rows, [0, 1, 2])
        self.assertEqual(proposed[0][0].mean(), 933.5)
        wrong = means.copy()
        wrong[1] += 1
        pixels = blocks.copy()
        pixels[2, 0] -= 1
        with (patch.object(audit.subprocess, "run"),
              patch.object(audit.subprocess, "check_output", return_value=audit.prores_bytes(pixels, 2)*4),
              patch.object(audit, "decoded_means", return_value=[wrong]*4)):
            data = audit.verified_prores_page(blocks.copy(), 2, [], Path("."), means=means)
        tiles = audit.prores_tiles(np.frombuffer(data, "<u2"), 2)
        np.testing.assert_array_equal(tiles[0], proposed[0][0])
        np.testing.assert_array_equal(tiles[1:], blocks[1:])

    def test_prores_quarter_code_keeps_integer_and_half_code_candidates(self):
        samples = np.array([[936, 930]*32], dtype="<u2")
        means = np.array([int(932.75*audit.DC_UNIT)], dtype="<u2")
        pages, rows = audit.prores_lt_candidates(samples, means)
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(pages[3][0], [937, 929]*32)
        np.testing.assert_array_equal(pages[7][0], [936, 929]*32)

    def test_prores_lt_reconstructs_attenuated_and_inverted_samples(self):
        row, col = np.indices((8, 8))
        sign = 1-2*((row+col//2) % 2)
        noisy = 935+2*sign
        noisy[0, :4] = [934, 940, 936, 930]
        stripe = 1-2*(col % 2)
        samples = np.stack([noisy, 933-3*stripe, 512+0*sign, 935+9*sign]).astype("<u2").reshape(-1, 64)
        pages, rows = audit.prores_lt_candidates(samples)
        np.testing.assert_array_equal(rows, [0, 1])
        self.assertEqual(len(pages), 4)
        np.testing.assert_array_equal(pages[-1][:2].reshape(2, 8, 8), [935+4*sign, 933-4*stripe])
        np.testing.assert_array_equal(pages[-1][2:], samples[2:])

    def test_prores_lt_rejects_a_single_wrong_code_in_each_proposal(self):
        blocks = np.zeros((24*56*2, 64), dtype="<u2")
        blocks[:2] = [936, 930]*32
        wrong = blocks.copy()
        wrong[:2, -1] += 1
        last = wrong.copy()
        last[0] = blocks[0]
        raw = audit.prores_bytes(wrong, 2)*3+audit.prores_bytes(last, 2)
        with (patch.object(audit.subprocess, "run"),
              patch.object(audit.subprocess, "check_output", return_value=raw)):
            data = audit.verified_prores_page(blocks.copy(), 2, [], Path("."), lt=True)
        tiles = audit.prores_tiles(np.frombuffer(data, "<u2"), 2)
        np.testing.assert_array_equal(tiles[0], [937, 929]*32)
        np.testing.assert_array_equal(tiles[1:], blocks[1:])

    def test_prores_422_alternate_replaces_only_better_blocks(self):
        fmt = ("yuv422p10le", "tv", None, None, None, None)
        stream = dict(codec_name="prores", width=16, height=8, source_formats={0: fmt})
        primary = np.full((1, 216), 1)
        alternate = primary.copy()
        alternate[0, :3] = [2, 1, 0]
        for profile in ("0", "1", "2"):
            with (patch.object(audit, "decode_sources", side_effect=lambda *a, stdout: stdout.write(bytes(512))),
                  patch.object(audit, "prores_encoder", return_value=("prores_aw", profile)),
                  patch.object(audit, "prores_ramp") as encode,
                  patch.object(audit, "prores_422_error", side_effect=[primary, alternate])):
                ramp, pages, *_ = audit.calibration_data(None, 1, Path("."), probe=(stream, ([0], [0], 1)))
            fallback = None if profile == "2" else ("prores_videotoolbox", profile)
            self.assertEqual([call.kwargs["encoder"] for call in encode.call_args_list],
                             [("prores_aw", profile), fallback])
            self.assertEqual(pages, 1)
            self.assertEqual(np.flatnonzero(ramp.use_alternate).tolist(), [2])

        def swatch(args, **kwargs):
            from types import SimpleNamespace
            value = 1 if args[3] == ramp.primary else 2
            data = audit.base64.b64encode(bytes([value])*(216*128*3))
            return SimpleNamespace(stdout=data+b"\n")

        with patch.object(audit.subprocess, "run", side_effect=swatch):
            _, table = audit.read_swatch_profiles("clip", [], ramp, pages, 16)
        np.testing.assert_array_equal(table[0, :4, 0, 0], [1, 1, 2, 1])

    def test_prores_apple_4444_and_xq_require_matching_grade_and_layout(self):
        frame = bytearray(160)
        struct.pack_into(">I4sHH4sHHB", frame, 0, len(frame), b"icpf", 148, 1, b"apl0", 448, 192, 0xc0)
        frame[27] = 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.mov"
            for tag, profile, weight, other in (("ap4h", "4", 4, 2), ("ap4x", "5", 2, 4)):
                stream = dict(codec_tag_string=tag, width=448, height=192, prores_packets={0: (0, 160)})
                frame[28:36] = bytes([weight]*8)
                path.write_bytes(frame)
                self.assertEqual(audit.prores_encoder(path, stream, [0]), ("prores_videotoolbox", profile))
                for offset, value in ((11, 0), (20, 0x80), (20, 0xc4), (28, other)):
                    changed = frame.copy()
                    changed[offset] = value
                    path.write_bytes(changed)
                    self.assertIsNone(audit.prores_encoder(path, stream, [0]))

    def test_prores_444_levels_average_before_rounding_and_keep_phase(self):
        row, col = np.indices((8, 8))
        sign = 1-2*((row+col) % 2)
        # Rounding individual samples first biases both phase means upward.
        noisy = 2048+sign*np.where(row < 4, 6, 2)
        raw = np.stack([noisy, 4096-noisy, 3732+sign, 4095+0*sign]).astype("<u2").reshape(4, 64)
        self.assertFalse(np.array_equal(audit.prores_input(raw, 1)[0], (512+sign).ravel()))
        expected = np.stack([512+sign, 512-sign, 933+0*sign, 1023+0*sign])
        np.testing.assert_array_equal(audit.prores_444_levels(raw).reshape(4, 8, 8), expected)

    def test_prores_709_candidates_require_full_precision_per_block(self):
        raw = np.full((24*56*3, 64), 3733, dtype="<u2")
        converted = np.full_like(raw, 59714)
        first, second = raw.copy(), raw.copy()
        first[1:3, 0] -= 1
        second[2, -1] += 1
        payload = audit.prores_bytes(first, 1)+audit.prores_bytes(second, 1)
        levels = np.full_like(raw, 932)
        levels[24*56:24*56+3, ::2] += 2
        with (patch.object(audit, "prores_444_levels", return_value=levels),
              patch.object(audit, "prores_709_page", return_value=converted),
              patch.object(audit.subprocess, "run") as encode,
              patch.object(audit.subprocess, "check_output", return_value=payload)):
            result = audit.verified_prores_page(raw, 1, [], Path("."), wide=True)
        self.assertIn("yuv444p16le", encode.call_args.args[0])
        tiles = audit.prores_tiles(np.frombuffer(result, "<u2"), 1)
        # Both match the first tile, only the converted page matches the
        # second, and neither matches the third despite equal rounded codes.
        np.testing.assert_array_equal(tiles[0], 932 << 6)
        np.testing.assert_array_equal(tiles[1], 59714)
        np.testing.assert_array_equal(tiles[2], 933 << 6)
        # Even an exact round trip cannot identify a flat tint.
        np.testing.assert_array_equal(tiles[3], 933 << 6)
        # Cb and Cr match both proposals independently. A single Y
        # mismatch must rule out that proposal for both chroma planes.
        for offset in (24*56, 2*24*56):
            np.testing.assert_array_equal(tiles[offset+1], 59714)
            np.testing.assert_array_equal(tiles[offset+2], 933 << 6)

    def test_prores_709_fit_uses_shared_phase_and_retries_one_color_at_a_time(self):
        row, col = np.indices((8, 8))
        sign = (1-2*((row//2+col//4) % 2)).ravel()
        blocks = np.stack([3732+sign, 2048+5*sign, 2048-3*sign]).astype("<u2")
        target = np.array([[3733, 3731], [2053, 2043], [2045, 2051]])*16

        grids = []

        def convert(samples, *, reverse=False, depth=10):
            if reverse:
                np.testing.assert_array_equal(samples[:, 0], target)
                return np.array([[[0, 65535]]]*3, dtype="<u2")
            self.assertEqual(samples.shape, (3, 343, 2))
            low = len(grids)
            grids.append(depth)
            if depth == 10:
                self.assertEqual((samples.min(), samples.max()), (0, 1023))
            else:
                np.testing.assert_array_equal(samples % 4, low)
                self.assertEqual((samples.min(), samples.max()), (low, 4092+low))
            # Put the nearest color last in input order, and the next
            # nearest one first. Score all channels, including Cr.
            values = np.full_like(samples, 0, dtype="<u2")
            values[:, -1] = target
            values[:, 0] = target
            values[2, 0] += 1
            return values

        with patch.object(audit, "prores_matrix_samples", side_effect=convert):
            fits = list(audit.prores_709_fits(blocks))
        self.assertEqual(grids, [10, 12, 12, 12])
        self.assertEqual(len(fits), 44)
        np.testing.assert_array_equal(fits[0], blocks*16)
        for proposal, phase in zip(fits[1:3], (1, -1)):
            expected = blocks*16
            expected[2, sign == phase] += 1
            np.testing.assert_array_equal(proposal, expected)

    def test_prores_12bit_matrix_keeps_fractional_codes_and_16bit_output(self):
        values = np.array([0, 1, 2, 3, 2047, 2048, 2049, 2050, 4092, 4093, 4094, 4095],
                          dtype="<u2").reshape(3, 1, 4)
        result = values*16+7
        with patch.object(audit.subprocess, "check_output", return_value=result.tobytes()) as convert:
            np.testing.assert_array_equal(audit.prores_matrix_samples(values, depth=12), result)
        args = convert.call_args.args[0]
        self.assertEqual([args[i+1] for i, arg in enumerate(args) if arg == "-pix_fmt"],
                         ["yuv444p12le", "yuv444p16le"])
        self.assertEqual(convert.call_args.kwargs["input"], values.tobytes())

    def test_prores_alpha_fit_precedes_other_pages_and_requires_three_exact_planes(self):
        raw = np.full((3*24*56, 64), 3733, dtype="<u2")
        first = raw.copy()
        first[-24*56, -1] -= 1
        payload = b"".join(audit.prores_bytes(page, 1) for page in (first, raw, raw, raw))
        fits = (np.full_like(raw, 59711), np.full_like(raw, 59716))
        with (patch.object(audit, "prores_709_fits", return_value=fits),
              patch.object(audit, "prores_709_page", return_value=raw),
              patch.object(audit.subprocess, "run"),
              patch.object(audit.subprocess, "check_output", return_value=payload)):
            result = audit.verified_prores_page(raw, 1, [], Path("."), wide=True, alpha=True)
        tiles = audit.prores_tiles(np.frombuffer(result, "<u2"), 1).reshape(3, -1, 64)
        np.testing.assert_array_equal(tiles[:, 0], 59716)
        np.testing.assert_array_equal(tiles[:, 1], 59711)

    def test_prores_inverse_matrix_uses_full_precision_and_rejects_malformed_output(self):
        values = np.arange(12, dtype="<u2").reshape(3, 1, 4)
        with patch.object(audit.subprocess, "check_output", return_value=values.tobytes()) as convert:
            np.testing.assert_array_equal(audit.prores_matrix_samples(values, reverse=True), values)
        args = convert.call_args.args[0]
        self.assertEqual([args[i+1] for i, arg in enumerate(args) if arg == "-colorspace"],
                         ["bt709", "smpte170m"])
        self.assertEqual([args[i+1] for i, arg in enumerate(args) if arg == "-pix_fmt"], ["yuv444p16le"]*2)
        with patch.object(audit.subprocess, "check_output", return_value=bytes(26)), self.assertRaises(ValueError):
            audit.prores_matrix_samples(values, reverse=True)

    def test_prores_709_page_preserves_color_planes_and_rejects_short_output(self):
        levels = np.repeat(np.array([933, 511, 513], dtype="<u2"), 448*192).reshape(-1, 64)
        output = np.repeat(np.array([59708, 32710, 32827], dtype="<u2"), 448*192).tobytes()
        with patch.object(audit.subprocess, "check_output", return_value=output) as convert:
            page = audit.prores_709_page(levels)
        args = convert.call_args.args[0]
        self.assertEqual([args[i+1] for i, arg in enumerate(args) if arg == "-colorspace"],
                         ["smpte170m", "bt709"])
        self.assertEqual(convert.call_args.kwargs["input"], audit.prores_bytes(levels, 1))
        self.assertEqual(audit.prores_bytes(page, 1), output)
        with patch.object(audit.subprocess, "check_output", return_value=output[:-2]), self.assertRaises(ValueError):
            audit.prores_709_page(levels)

    def test_prores_wide_input_keeps_alpha_lookup_and_respects_encoder_and_matrix(self):
        page = np.zeros((1, 24, 56, 192), dtype="<u2")
        for encoder, tags, shift in ((("prores_videotoolbox", "4"), ["-colorspace", "bt709"], 6),
                                     (("prores_videotoolbox", "5"), ["-colorspace", "bt709"], 6),
                                     (("prores_videotoolbox", "5"), ["-color_trc", "bt709"], 0),
                                     (None, ["-colorspace", "bt709"], 0)):
            def capture(args, *, stdin, check):
                self.assertIn("yuva444p16le" if shift else "yuva444p10le", args)
                pixels = np.frombuffer(stdin.read(), "<u2").reshape(2, 4, 192, 448)
                np.testing.assert_array_equal(pixels[0, 3], 1023 << shift)
                np.testing.assert_array_equal(pixels[1, :3, 0, 0], np.array([64, 512, 512]) << shift)
                codes = pixels[1, 3, ::8, ::8].ravel()
                np.testing.assert_array_equal(codes[:1024], np.arange(1024) << shift)

            with (patch.object(audit, "verified_prores_page", return_value=bytes(448*192*6)) as verify,
                  patch.object(audit.subprocess, "run", side_effect=capture)):
                audit.prores_ramp(Path("ramp.mov"), page, 1, tags, True, encoder=encoder)
            self.assertEqual(verify.call_args.kwargs["wide"], bool(shift))

    def test_prores_periodic_completion_preserves_known_signs_and_inverse(self):
        # Only the four central rows carry any contrast. The two end
        # pairs of columns distinguish the wide cells from a flat block.
        row, col = np.indices((8, 8))
        sign = 1-2*((row+col//4) % 2)
        partial = sign.copy()
        partial[[0, 1, 6, 7]] = 0
        partial[:, 2:6] = 0
        samples = np.stack((938+partial, 512-partial)).astype("<u2").reshape(2, 64)
        proposed, rows = audit.prores_candidates(samples)
        np.testing.assert_array_equal(rows, [0, 1])
        np.testing.assert_array_equal(proposed[0].reshape(2, 8, 8), [938+sign, 512-sign])

    def test_prores_periodic_estimate_ignores_isolated_ringing(self):
        row, col = np.indices((8, 8))
        target = 938+3*(1-2*((row+col) % 2))
        samples = target.copy()
        samples[0, :4] = [939, 935, 942, 934]
        samples[0, -1] = 937
        proposed, rows = audit.prores_candidates(samples.astype("<u2").reshape(1, 64))
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(proposed[1].reshape(8, 8), target)
        # A conflicting sign rules out the periodic proposal. A distance
        # of three codes also excludes the near-binary correlation path.
        samples[1, 0] = 941
        proposed, rows = audit.prores_candidates(samples.astype("<u2").reshape(1, 64))
        self.assertEqual(len(rows), 0)
        np.testing.assert_array_equal(proposed[0].reshape(8, 8), samples)

    def test_prores_proposals_choose_first_exact_match_per_block(self):
        # Both reconstructions match block zero, only the median matches
        # block one, and neither matches block two.
        source = np.zeros((24*56*2, 64), dtype="<u2")
        source[:3] = [943, 937, 942, 938, 942, 938, 943, 937]*8
        first, second = source.copy(), source.copy()
        first[1:3, -1] += 1
        second[2, 0] -= 1
        decoded = audit.prores_bytes(first, 2)+audit.prores_bytes(second, 2)
        with (patch.object(audit.subprocess, "run"),
              patch.object(audit.subprocess, "check_output", return_value=decoded)):
            data = audit.verified_prores_page(source.copy(), 2, [], Path("."))
        tiles = audit.prores_tiles(np.frombuffer(data, "<u2"), 2)
        np.testing.assert_array_equal(tiles[0], [943, 937]*32)
        np.testing.assert_array_equal(tiles[1], [942, 938]*32)
        np.testing.assert_array_equal(tiles[2], source[2])

    def test_prores_periodic_recovery_rejects_missing_and_extra_pages(self):
        blocks = np.zeros((24*56*3, 64), dtype="<u2")
        blocks[0] = [3720, 3736]*32
        blocks[0, 0] += 4
        frame = audit.prores_bytes(blocks, 1)
        for data in (frame[:-2], frame+frame):
            with (patch.object(audit.subprocess, "run"),
                  patch.object(audit.subprocess, "check_output", return_value=data),
                  self.assertRaises(ValueError)):
                audit.verified_prores_page(blocks, 1, [], Path("."))

    def test_prores_two_level_candidate_requires_exact_source_precision(self):
        # All planes have the same rounded input. Reject only the tile
        # whose decoded 12-bit sample differs, even by a single low bit.
        raw = np.zeros((3, 24, 56, 64), dtype="<u2")
        raw[:, 0, :2] = [3720, 3736]*32
        raw[:, 0, :2, 0] += 4
        decoded = raw.copy()
        decoded[:, 0, 1, 1] -= 1
        pixels = decoded.reshape(3, 24, 56, 8, 8).transpose(0, 1, 3, 2, 4)
        with (patch.object(audit.subprocess, "run") as encode,
              patch.object(audit.subprocess, "check_output", return_value=pixels.tobytes())):
            data = audit.verified_prores_page(raw.reshape(-1, 64), 1, [], Path("."))
        proposed = np.frombuffer(encode.call_args.kwargs["input"], "<u2").reshape(3, 192, 448)
        np.testing.assert_array_equal(proposed[:, 0, :16], np.tile([930, 934]*8, (3, 1)))
        restored = np.frombuffer(data, "<u2").reshape(3, 192, 448)
        np.testing.assert_array_equal(restored[:, 0, :8], np.tile([930, 934]*4, (3, 1)))
        np.testing.assert_array_equal(restored[:, 0, 8:16], audit.prores_input(raw[:, 0, 1, :8], 1))

    def test_prores_calibration_only_considers_selected_sources(self):
        fmt = ("yuva444p12le", "tv", "bt709", "bt709", "bt709", "left")
        stream = dict(codec_name="prores", width=1, height=1, source_formats={2: fmt, 3: ("yuv444p12le", *fmt[1:])})
        with (patch.object(audit, "decode_sources", side_effect=lambda *a, stdout: stdout.write(bytes(8))),
              patch.object(audit.subprocess, "run") as run):
            root = Path(".")
            self.assertEqual(audit.calibration(None, 2, root, probe=(stream, ([2, 3], [], 0)))[1], 0)
            run.assert_not_called()
            _, pages, _ = audit.calibration(None, 2, root, probe=(stream, ([2, 2], [], 0)))
            self.assertEqual(pages, 2)
            self.assertEqual(run.call_args.args[0].count("bt709"), 6)

    def test_prores_alpha_uses_last_page_after_color_lookup(self):
        geometry = (2, 1), (0, 0, 2, 1), (1, 0, 0, 1)
        planes = [(np.array([[0, 1344*64]]), geometry)]
        table = np.zeros((3, 1344, 64, 4), dtype=np.uint8)
        table[1, 0, 0, :3] = [255, 0, 128]
        table[2, [896, 1023], 0, 3] = [224, 255]
        with (patch.object(audit, "probe_data", return_value=({}, ([0], [0], 1))),
              patch.object(audit, "calibration_data", return_value=("ramp", 3, planes, [np.array([[896, 1023]])], 8)),
              patch.object(audit, "read_swatch_profiles", return_value=([], table))):
            rgb = audit.video_profiles(None, [0])[0][1]
            np.testing.assert_array_equal(rgb[0], [[31]*3, [255, 0, 128]])

    def test_prores_transforms_source_rgb_before_white_compositing(self):
        from PIL import Image, ImageCms
        stream = dict(width=3, height=1, source_formats={2: ("yuva444p12le",), 5: ("yuva444p12le",)})
        with tempfile.TemporaryDirectory() as tmp:
            paths = {i: Path(tmp) / f"{i}.png" for i in (2, 5)}
            for index, path in paths.items():
                image = Image.new("RGBA", (3, 1))
                image.putdata([(10, 20, 30, 0), (index, 20, 30, 128), (40, 50, 60, 255)])
                image.save(path)

            def transform(image, offset):
                self.assertEqual(image.mode, "RGB")
                return image.point(lambda x: x+offset)

            with (patch.object(audit, "source_pngs", return_value=paths),
                  patch.object(ImageCms, "applyTransform", side_effect=transform)):
                # Repeated source 5 has a different ICC transform at its
                # second presentation. The white backing stays white.
                frames = audit.prores_srgb(None, stream, [5, 2, 5], [10, 20, 30])
                for rgb, red, offset in zip(frames, [135, 138, 145], [10, 20, 30], strict=True):
                    np.testing.assert_array_equal(rgb[0, 0], [255]*3)
                    self.assertEqual(rgb[0, 1, 0], red)
                    np.testing.assert_array_equal(rgb[0, 2], np.array([40, 50, 60])+offset)
                Image.new("RGB", (3, 1)).save(paths[2])
                with self.assertRaisesRegex(ValueError, "missing ProRes alpha"):
                    audit.prores_srgb(None, stream, [2], [10])

    def test_fractional_crop_interpolates_srgb_after_lookup(self):
        table = np.array([[0]*3, [255]*3, [80]*3], dtype=np.uint8)
        indexes = np.array([[0, 2, 1]])
        geometry = (2, 1), (Fraction(1, 2), 0, 2, 1), (1, 0, 0, 1)
        rgb, = audit.calibrated_frames(table, [(indexes, geometry)])
        np.testing.assert_array_equal(rgb, [[[40]*3, [167]*3]])

    def test_strict_video_mean_after_color_conversion(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (32, 32), (253,)*3).save(root / "1.png")
            ramp = np.zeros((256, 3), dtype=np.uint8)
            ramp[233] = (252, 253, 252)
            patches = np.empty((4, 2, 16, 16, 3), dtype=np.float32)
            patches[:] = audit.normalized_bytes()[ramp[233]]
            actual = dict(grid=[[0, 1, 1]], patches=patches, slots=[0])

            geometry = (32, 32), (0, 0, 32, 32), (1, 0, 0, 1)
            profile = None, audit.calibrated_frames(ramp, [(np.full((32, 32), 233), geometry)])[0]

            def check():
                audit.verify_pixels(actual, root, iter([0, 0]), profiles=[profile])

            check()
            # Alter just under 1/4 of each temporal plane by one code value.
            patches[0, :] = audit.normalized_bytes()[ramp[233]+1]
            patches[0, :, 0, 0, 0] = audit.normalized_bytes()[252]
            check()
            patches[0, :, 0, 0, 0] = audit.normalized_bytes()[253]
            with self.assertRaisesRegex(ValueError, "wrong decoded frame"):
                check()

    def test_case_errors(self):
        expected = ["KS1", "KS1", "KS2"]
        for text, count, only in (("KS1 Ks1 ks2", 2, True), ("ks1 ks1 KS2", 2, True),
                                  ("KS1 KS1 KS2", 0, False), ("KS1 KS1 KS2 ks1", 0, False),
                                  ("KS1 KS1 Kx2", 0, False), ("KS1 KS1 ks3", 0, False),
                                  ("ks2 KS1 KS1", 1, False), ("KS1 ks2", 1, False)):
            with self.subTest(text=text):
                result = audit.score(text, expected)
                self.assertEqual(len(result["case_errors"]), count)
                self.assertEqual(result["case_only"], only)
                self.assertEqual(result["passed"], text == "KS1 KS1 KS2")

    def test_byte_round_trip(self):
        values = audit.normalized_bytes()
        np.testing.assert_array_equal(np.rint((values+1)*127.5), np.arange(256))
        np.testing.assert_array_equal(values.view(np.uint32) & 65535, 0)

    def test_native_patch_bytes(self):
        from PIL import Image
        patches = np.ones((8, 2, 16, 16, 3), dtype=np.float32)
        actual = dict(grid=[[0, 1, 1], [0, 1, 1]], patches=patches, slots=[0, 1, 1])
        with patch("PIL.Image.open", side_effect=lambda p: Image.new("RGB", (32, 32), "white")):
            def verify():
                audit.verify_pixels(actual, Path("."), iter([0, 1, 1, 1]))

            verify()
            for value in (1.0078125, -1.0078125, np.nan, np.inf, -np.inf, .99609375):
                patches[0, 0, 0, 0, 0] = value
                with self.subTest(value=value), self.assertRaises(ValueError):
                    verify()
            patches[0, 0, 0, 0, 0] = audit.normalized_bytes()[254]
            verify()  # one channel difference is permitted for video
            actual["slots"] = []
            with self.assertRaisesRegex(ValueError, "image pixels"):
                verify()
            actual["slots"] = [0, 1, 1]
            for plane in (0, 1):  # shared slot and padded tail
                patches.fill(1)
                patches[4, plane, 0, 0, 0] = audit.normalized_bytes()[254]
                with self.subTest(plane=plane), self.assertRaisesRegex(ValueError, "repeated frame"):
                    verify()

    def test_admission_bounds(self):
        from visual_sampling import check_dimensions, probe, sample
        for size in ((8192, 128), (4096, 4096)):
            check_dimensions(*size)
        for size in ((8193, 256), (256, 8193), (4097, 4096)):
            with self.assertRaisesRegex(ValueError, "media_limit"):
                check_dimensions(*size)
        with self.assertRaisesRegex(ValueError, "media_invalid"):
            check_dimensions(8192, 127)
        # Pure sampling can describe nine slots even when the padded raster
        # would be rejected. The file probe must enforce the resource limit.
        pts = list(range(0, 9000000, 1000000))
        self.assertEqual(sample(pts, 9000000, False, 4)[0], list(range(9)))
        stream = dict(width=3840, height=2160)
        with patch("visual_sampling.probe_data", return_value=(stream, (range(9), pts, 9000000))):
            for paired in (False, True):
                with self.assertRaisesRegex(ValueError, "padded frame budget"):
                    probe("test", paired)
                self.assertEqual(probe("test", paired, end=8000000)[0], list(range(8)))
        for duration in (600000000, 600000001):
            with patch("visual_sampling.probe_data", return_value=(stream, (range(9), pts, duration))):
                if duration == 600000000:
                    self.assertEqual(probe("test", True, end=1000000)[0], [0])
                else:
                    with self.assertRaisesRegex(ValueError, "media_limit"):
                        probe("test", True, end=1000000)

    def test_frame_count_limit_before_interval(self):
        from visual_edits import timeline
        self.assertEqual(timeline(range(72000), Fraction(1, 120), Fraction(1), [])[0], list(range(120)))
        with self.assertRaisesRegex(ValueError, "frame count"):
            timeline(range(72001), Fraction(1, 120), Fraction(1), [])

    def test_neutral_probe_preserves_other_tracks_and_header_fields(self):
        from visual_edits import clear_display_geometry

        def box(kind, payload):
            return struct.pack(">I4s", len(payload)+8, kind) + payload

        def movie(version, matrix, extent):
            prefix = bytes([version]) + bytes(11+8*version)
            mvhd = box(b"mvhd", prefix+bytes(24+4*version)+matrix+bytes(28))

            def track(number, transform):
                fields = prefix+struct.pack(">I", number)+bytes(24+4*version)
                return box(b"trak", box(b"tkhd", fields+transform+(extent if number == 2 else b"z"*8)))

            return box(b"moov", mvhd+track(1, b"x"*36)+track(2, matrix))

        identity = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "neutral.mp4"
            for version in (0, 1):
                path.write_bytes(movie(version, b"y"*36, b"z"*8))
                clear_display_geometry(path, 2)
                self.assertEqual(path.read_bytes(), movie(version, identity, bytes(8)))
                path.write_bytes(movie(version, identity, bytes(7)))
                with self.assertRaisesRegex(ValueError, "short display geometry"):
                    clear_display_geometry(path, 2)

    def test_video_sample_descriptions(self):
        from visual_edits import sample_geometry

        def box(kind, payload):
            return struct.pack(">I4s", len(payload)+8, kind) + payload

        def track(number, count, entries, version=0):
            prefix = bytes([version]) + bytes(11+version*8) + struct.pack(">I", number) + bytes(24+version*4)
            matrix = struct.pack(">9i", 0, 65536, 0, -65536, 0, 0, 0, 0, 1 << 30)
            tkhd = box(b"tkhd", prefix+matrix+struct.pack(">II", 0x80000001, 0x00800002))
            stsd = box(b"stsd", struct.pack(">II", 0, count) + entries)
            return box(b"trak", tkhd + box(b"mdia", box(b"minf", box(b"stbl", stsd))))

        header = bytes(24) + struct.pack(">HH", 160, 128) + bytes(46)
        rgb = header + struct.pack(">HH", 24, 65535)
        indexed = header + struct.pack(">HH", 8, 0) + bytes(16)
        crop = box(b"clap", struct.pack(">4IiIiI", 40, 1, 96, 1, -1, 2, 0, 1))
        wide = box(b"pasp", struct.pack(">II", 2**32-2, 2**31-1))
        short = box(b"pasp", struct.pack(">II", 2, 1))
        first = box(b"apcn", rgb + crop + wide)
        second = box(b"png ", indexed + crop + short)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.mov"

            def read(count, entries, version=0):
                path.write_bytes(box(b"moov", track(1, 0, b"") + track(2, count, entries, version)))
                return sample_geometry(path, 2)

            for version in (0, 1):
                self.assertEqual(read(2, first+second, version),
                                 ((160, 128), (40, 96, Fraction(-1, 2), 0), 2, (0, 65536, -65536, 0),
                                  (0x80000001, 0x00800002)))
            # An isolated frame header does not set AVFoundation's matrix.
            read(1, first)
            self.assertIsNone(audit.prores_matrix(path, 2, "bt709"))
            for kind, extra in ((b"nclc", b""), (b"nclx", b"\0")):
                colr = box(b"colr", kind+struct.pack(">HHH", 2, 2, 6)+extra)
                declared = box(b"apcn", rgb+crop+wide+colr)
                read(2, declared+declared)
                self.assertEqual(audit.prores_matrix(path, 2, "bt709"), "smpte170m")
                read(2, declared+first)
                self.assertEqual(audit.prores_matrix(path, 2, "bt709"), "bt709")
            with self.assertRaisesRegex(ValueError, "description count"):
                read(1, first+second)
            for dimension in (24, 26):
                for extent, code in ((192, "media_invalid"), (8193, "media_limit")):
                    changed = bytearray(indexed)
                    struct.pack_into(">H", changed, dimension, extent)
                    with self.assertRaisesRegex(ValueError, code):
                        read(2, first+box(b"png ", changed+crop+short))
            for payload in (rgb+short, rgb+crop+short+wide, rgb+crop+box(b"pasp", bytes(7)),
                            rgb+crop+box(b"pasp", struct.pack(">II", 1, 2)), indexed[:-1], rgb[:-1]):
                with self.assertRaisesRegex(ValueError, "media_invalid"):
                    read(2, first+box(b"jpeg", payload))

    def test_edit_boxes(self):
        from visual_edits import read_edits

        def box(kind, data):
            return struct.pack(">I4s", len(data)+8, kind) + data

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "movie.mov"
            for version in (0, 1):
                prefix = bytes([version])+bytes(11+8*version)
                mvhd = box(b"mvhd", prefix + struct.pack(">IQ" if version else ">II", 1000, 1250))
                tkhd = box(b"tkhd", prefix + struct.pack(">I", 3))
                entry = struct.Struct(">Qqi" if version else ">Iii")
                raw = bytes([version])+bytes(3)+struct.pack(">I", 2)
                raw += entry.pack(250, -1, 65536) + entry.pack(1000, 900, 65536)
                for payload in (raw, raw[:-1], raw+b"x"):
                    track = box(b"trak", tkhd+box(b"edts", box(b"elst", payload)))
                    path.write_bytes(box(b"mdat", b"elst")+box(b"moov", mvhd+track))
                    if payload == raw:
                        self.assertEqual(read_edits(path, 3), (Fraction(5, 4), [(Fraction(1, 4), -1, 1), (1, 900, 1)]))
                    else:
                        with self.assertRaises(ValueError):
                            read_edits(path, 3)

    def test_edit_clock(self):
        from visual_edits import timeline
        from visual_sampling import probe, probe_plan
        edits = [(Fraction(1, 4), -1, 1), (Fraction(1), 1, 1), (Fraction(1), 1, 1)]
        clock = timeline([0, 2, 4, 6], Fraction(1, 4), Fraction(9, 4), edits)
        self.assertEqual(clock, ([1, 2, 1, 2], [500000, 1000000, 1500000, 2000000], 2250000))
        with patch("visual_sampling.probe_data", return_value=(dict(width=64, height=64), clock)):
            self.assertEqual(probe_plan("test", True, 1000000, 2000000), ([2, 1], [1000000, 1500000], [1, 2]))
            with self.assertRaises(ValueError):
                probe("test", False, end=500000)
            self.assertEqual(probe("test", False, end=500001), ([1], [500000]))

    def test_signed_fragment_clock(self):
        from visual_edits import fragment_clock

        def box(kind, data):
            return struct.pack(">I4s", len(data)+8, kind) + data

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fragment.mp4"
            trex = box(b"trex", struct.pack(">6I", 0, 3, 1, 5, 0, 0))
            tkhd = box(b"tkhd", bytes(12)+struct.pack(">I", 3))
            trak = box(b"trak", tkhd+box(b"mdia", box(b"minf", box(b"stbl", b""))))
            movie = box(b"moov", trak+box(b"mvex", trex))
            header = box(b"tfhd", struct.pack(">II", 0, 3))
            # In decode order: 100, 110, 105. The second run inherits DTS.
            first = box(b"trun", struct.pack(">IIII", 0x1000800, 2, 0, 5))
            last = box(b"trun", struct.pack(">IIii", 0x1000900, 1, 5, -5))
            for version in (0, 1):
                base = box(b"tfdt", struct.pack(">IQ" if version else ">II", version << 24, 100))
                path.write_bytes(movie + box(b"moof", box(b"traf", header+base+first+last)))
                for shift in (0, 5):
                    self.assertEqual(fragment_clock(path, 3, [100+shift, 105+shift, 110+shift]), ([100, 105, 110], 0))
                with self.assertRaisesRegex(ValueError, "fragment timestamps"):
                    fragment_clock(path, 3, [105, 110, 116])
                with self.assertRaisesRegex(ValueError, "fragment sample table"):
                    fragment_clock(path, 3, [105, 110])

            sizes = box(b"stsz", struct.pack(">III", 0, 1, 2))
            ctts = box(b"ctts", struct.pack(">IIIiIi", 1 << 24, 2, 1, 5, 1, -5))
            for count in (2, 1, 3):
                stts = box(b"stts", struct.pack(">IIII", 0, 1, count, 5))
                table = box(b"stbl", sizes+stts+ctts)
                track = box(b"trak", tkhd+box(b"mdia", box(b"minf", table)))
                movie = box(b"moov", track+box(b"mvex", trex))
                path.write_bytes(movie + box(b"moof", box(b"traf", header+base+first+last)))
                ticks = [0, 5, 105, 110, 115]
                if count != 2:
                    with self.assertRaisesRegex(ValueError, "sample time"):
                        fragment_clock(path, 3, ticks)
                    continue
                self.assertEqual(fragment_clock(path, 3, ticks), ([0, 5, 100, 105, 110], 2))
                for index in (1, 3):
                    changed = ticks.copy()
                    changed[index] += 1
                    with self.assertRaisesRegex(ValueError, "fragment timestamps"):
                        fragment_clock(path, 3, changed)
                with self.assertRaisesRegex(ValueError, "incomplete fragment samples"):
                    fragment_clock(path, 3, ticks+[120])

            # The second prefix sample follows two run samples in display
            # order. Only the latter samples get FFprobe's offset.
            ctts = box(b"ctts", struct.pack(">IIIiIi", 1 << 24, 2, 1, 0, 1, 103))
            stts = box(b"stts", struct.pack(">IIII", 0, 1, 2, 5))
            table = box(b"stbl", sizes+stts+ctts)
            track = box(b"trak", tkhd+box(b"mdia", box(b"minf", table)))
            movie = box(b"moov", track+box(b"mvex", trex))
            path.write_bytes(movie + box(b"moof", box(b"traf", header+base+first+last)))
            self.assertEqual(fragment_clock(path, 3, [0, 101, 106, 108, 111]), ([0, 100, 105, 108, 110], 2))
            for ticks in ([0, 101, 106, 109, 111], [0, 101, 107, 108, 111]):
                with self.assertRaisesRegex(ValueError, "fragment timestamps"):
                    fragment_clock(path, 3, ticks)

    def test_fragment_duration(self):
        from visual_edits import timeline
        ticks = [2, 3, 4, 5]
        self.assertEqual(timeline(ticks, Fraction(1), 0, [], 1)[2], 6000000)
        self.assertEqual(timeline(ticks, Fraction(1), 0, [(0, 2, Fraction(1))], 1),
                         ([0, 1, 2, 3], [0, 1000000, 2000000, 3000000], 4000000))
        self.assertEqual(timeline(ticks, Fraction(1), Fraction(4), [], 1)[0], [0, 1])
        with self.assertRaisesRegex(ValueError, "unknown presentation end"):
            timeline(ticks, Fraction(1), 0, [])

    def test_movie_time_round_once(self):
        from visual_edits import timeline
        ticks = [32768, 49152, 65536, 81920]
        length = Fraction(62259, 16384)
        self.assertEqual(timeline(ticks, Fraction(1, 16384), length, [(length, 36045, 1)]),
                         ([1, 2, 3], [799988, 1799988, 2799988], 3799988))
        self.assertEqual(timeline([1], Fraction(1, 2000000), Fraction(1), [])[1], [1])

    def test_fixture_uses_presentation_order(self):
        plan = ([5, 6, 7], [0, 1000000, 2000000], [0, 1, 2])
        with patch.object(audit, "probe_plan", return_value=plan):
            self.assertEqual(audit.fixture_plan(Path("."), 3, True), plan)

    def test_slot_and_tail(self):
        from PIL import Image
        a = dict(grid=[[0, 1, 1]], slots=[0, 1], patches=np.zeros((4, 2, 16, 16, 3)))
        a["patches"][:, 0] = -1
        a["patches"][:, 1] = 1
        def source(path):
            return Image.new("RGB", (32, 32), "black" if path.stem == "1" else "white")
        with patch("PIL.Image.open", source):
            audit.verify_pixels(a, audit.Path("."), iter([0, 1]))
            for mutation in ([1, 0], [0, 0], [1, 1]):
                with self.assertRaises(ValueError):
                    audit.verify_pixels(a, audit.Path("."), iter(mutation))

    def test_down_projection_rounding(self):
        # (step, output channel, affine dot, decoded-half dot, MLX and native low)
        cases = [
            (62, 7, -6.79854288, -6.79641880, -.26171875, -.263671875),
            (62, 55, -19.81125369, -19.81313502, -.03515625, -.034423828125),
            (92, 163, -10.21902430, -10.21817330, -.18359375, -.1845703125),
            (92, 186, -17.56223798, -17.56373945, -.054443359375, -.05322265625),
            (93, 12, -26.06394795, -26.06164829, -.009521484375, -.009765625),
            (93, 135, -17.56187670, -17.56318796, -.054443359375, -.05322265625),
        ]
        def bf16(x):
            u = int(np.float32(x).view(np.uint32))
            return np.uint32((u + 32767 + ((u >> 16) & 1)) & 0xffff0000).view(np.float32)
        def low(x):
            z = bf16(x) / 4
            return bf16(z / (1 + np.exp(-z)))
        for step, channel, affine, half, mlx, native in cases:
            with self.subTest(step=step, channel=channel):
                self.assertEqual(low(affine), mlx)
                self.assertEqual(low(half), native)


if __name__ == "__main__":
    unittest.main()
