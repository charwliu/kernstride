#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include "image_grid.hpp"
#include "video_plan.hpp"
#include "vision.hpp"

#include <vector>
namespace engine::cli {
namespace {
    struct InvalidMedia : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    void ensure(bool ok, const char* msg) {
        if (!ok)
            throw InvalidMedia(msg);
    }
    void require_resource(bool ok, const char* msg) {
        if (!ok)
            throw std::runtime_error(msg);
    }
    // The media process receives only private copies created by the loopback frontend.
    // Probe and decode repeat the same bounded frame selection and compare plans.
    struct Frame {
        CVPixelBufferRef pixels = nullptr;
        CVMetalTextureRef mapped = nullptr;
        id<MTLTexture> texture = nil;
        ~Frame() {
            if (mapped)
                CFRelease(mapped);
            if (pixels)
                CFRelease(pixels);
        }
    };
    struct TrackDrawing {
        CGSize display;
        CGAffineTransform transform;
        CGRect aperture;
        CGRect enclosure;
        CGRect frame;
    };
    // Each encode owns its file until it succeeds. Keep completed groups
    // provisional until the entire sampled video has been decoded.
    struct VideoPatches {
        std::vector<std::string> files;
        ~VideoPatches() {
            for (const auto& file : files)
                unlink(file.c_str());
        }
    };
    struct Converter {
        static uint64_t device_limit() {
            const auto value = std::getenv("KS_WORKER_MEDIA_DEVICE");
            return value ? std::stoull(value) : UINT64_MAX;
        }
        const uint64_t limit = device_limit();
        gpu::PatchEncoder patches;
        id<MTLDevice> device = (__bridge id<MTLDevice>)patches.device();
        CVMetalTextureCacheRef cache = nullptr;
        // write() waits for GPU completion. Only the other half of an
        // outstanding pair can still reference a slot when raster() starts.
        std::shared_ptr<Frame> slots[2];
        size_t uploaded = 0;
        explicit Converter(int lock = -1) : patches(limit, lock) {
            const auto force = std::getenv("KS_VISION_FORCE_UPLOAD");
            if (!force || std::string_view(force) != "1")
                CVMetalTextureCacheCreate(nullptr, nullptr, device, nullptr, &cache);
        }
        ~Converter() {
            if (cache)
                CFRelease(cache);
            if (std::getenv("KS_VISION_AUDIT") || uploaded)
                fprintf(stderr, "vision uploaded_bytes=%zu\n", uploaded);
        }
        std::shared_ptr<Frame> raster(CGImageRef image, unsigned w, unsigned h, CGSize unscaled = {},
                                      const TrackDrawing* drawing = nullptr) {
            ensure(image, "Missing raster");
            // A composition generator scales the entire picture to tkhd,
            // ignoring clap offsets. Crop in top-left coded coordinates before
            // scaling or rotating. Keep fractional edges for the final draw.
            std::unique_ptr<CGImage, decltype(&CGImageRelease)> crop(nullptr, CGImageRelease);
            CGRect aperture = CGRectZero;
            if (drawing && !CGRectEqualToRect(drawing->aperture, drawing->frame)) {
                ensure(CGImageGetWidth(image) == drawing->frame.size.width &&
                           CGImageGetHeight(image) == drawing->frame.size.height, "Coded raster extent");
                auto rect = drawing->enclosure;
                crop.reset(CGImageCreateWithImageInRect(image, rect));
                ensure(crop && CGImageGetWidth(crop.get()) == rect.size.width &&
                           CGImageGetHeight(crop.get()) == rect.size.height, "Video aperture crop");
                image = crop.get();
                aperture = CGRectOffset(drawing->aperture, -rect.origin.x, -rect.origin.y);
            }
            const auto width = CGImageGetWidth(image), height = CGImageGetHeight(image);
            // Rotated tracks can retain the clean aperture's original pixel spacing.
            const auto source = drawing ? drawing->display : CGSizeMake(w, h);
            ensure(crop || (width == std::round(source.width) && height == std::round(source.height)) ||
                       (width == std::round(unscaled.width) && height == std::round(unscaled.height)),
                   "Raster extent");
            auto& f = slots[slots[0].use_count() > 1];
            require_resource(f.use_count() <= 1, "Frame still in use");
            if (!f) {
                f = std::make_shared<Frame>();
                NSDictionary* props = @{
                    (__bridge NSString*)kCVPixelBufferIOSurfacePropertiesKey : @{},
                    (__bridge NSString*)kCVPixelBufferMetalCompatibilityKey : @YES
                };
                require_resource(CVPixelBufferCreate(nullptr, w, h, kCVPixelFormatType_32BGRA,
                                                     (__bridge CFDictionaryRef)props, &f->pixels) == kCVReturnSuccess,
                                 "Pixel allocation");
            }
            auto pixels = f->pixels;
            require_resource(CVPixelBufferLockBaseAddress(pixels, 0) == kCVReturnSuccess, "Pixel lock");
            auto stride = CVPixelBufferGetBytesPerRow(pixels);
            auto base = CVPixelBufferGetBaseAddress(pixels);
            if (!base || stride < size_t(w) * 4) {
                CVPixelBufferUnlockBaseAddress(pixels, 0);
                throw std::runtime_error("Invalid pixel storage");
            }
            std::memset(base, 255, stride * h);
            auto color = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            auto context =
                CGBitmapContextCreate(base, w, h, 8, stride, color,
                                      unsigned(kCGImageAlphaPremultipliedFirst) | unsigned(kCGBitmapByteOrder32Little));
            CGColorSpaceRelease(color);
            if (!context) {
                CVPixelBufferUnlockBaseAddress(pixels, 0);
                throw std::runtime_error("Pixel conversion");
            }
            if (drawing) {
                // Track coordinates have a downward Y axis. Centering the transformed
                // rectangle removes the track translation and preserves all four corners.
                const auto t = drawing->transform;
                CGContextTranslateCTM(context, w * .5, h * .5);
                CGContextConcatCTM(context, CGAffineTransformMake(t.a, -t.b, -t.c, t.d, 0, 0));
                auto dest = CGRectMake(-source.width * .5, -source.height * .5, source.width, source.height);
                if (crop && !CGRectEqualToRect(aperture, CGRectMake(0, 0, width, height))) {
                    CGContextClipToRect(context, dest);
                    const auto sx = source.width / aperture.size.width, sy = source.height / aperture.size.height;
                    dest.origin.x -= aperture.origin.x * sx;
                    dest.origin.y -= (height - CGRectGetMaxY(aperture)) * sy;
                    dest.size = CGSizeMake(width * sx, height * sy);
                }
                CGContextDrawImage(context, dest, image);
            } else {
                CGContextDrawImage(context, CGRectMake(0, 0, w, h), image);
            }
            CGContextRelease(context);
            require_resource(CVPixelBufferUnlockBaseAddress(pixels, 0) == kCVReturnSuccess, "Pixel unlock");
            uint64_t remaining = limit;
            for (const auto& other : slots) {
                if (other && other != f) {
                    if (other->texture.allocatedSize > remaining) throw gpu::PatchEncoder::DeviceLimit{};
                    remaining -= other->texture.allocatedSize;
                }
            }
            if (uint64_t(w) * h * 4 > remaining) throw gpu::PatchEncoder::DeviceLimit{};
            if (!f->texture && cache &&
                CVMetalTextureCacheCreateTextureFromImage(nullptr, cache, pixels, nullptr, MTLPixelFormatBGRA8Unorm, w,
                                                          h, 0, &f->mapped) == kCVReturnSuccess)
                f->texture = CVMetalTextureGetTexture(f->mapped);
            if (!f->texture) {
                auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                               width:w
                                                                              height:h
                                                                           mipmapped:NO];
                desc.storageMode = MTLStorageModeShared;
                if ([device heapTextureSizeAndAlignWithDescriptor:desc].size > remaining)
                    throw gpu::PatchEncoder::DeviceLimit{};
                f->texture = [device newTextureWithDescriptor:desc];
                if (f->mapped) {
                    CFRelease(f->mapped);
                    f->mapped = nullptr;
                }
            }
            if (f->texture.allocatedSize > remaining) throw gpu::PatchEncoder::DeviceLimit{};
            if (!f->mapped) {
                require_resource(f->texture && CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly) ==
                                                   kCVReturnSuccess,
                                 "Pixel upload");
                [f->texture replaceRegion:MTLRegionMake2D(0, 0, w, h)
                              mipmapLevel:0
                                withBytes:CVPixelBufferGetBaseAddress(pixels)
                              bytesPerRow:stride];
                require_resource(CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly) ==
                                     kCVReturnSuccess,
                                 "Upload unlock");
                uploaded += size_t(w) * h * 4;
            }
            return f;
        }
        void write(NSString* file, unsigned gw, unsigned gh, const Frame& a, const Frame& b) {
            patches.encode({file.fileSystemRepresentation, gh, gw}, (__bridge void*)a.texture,
                           (__bridge void*)b.texture);
        }
    };
    // AVFoundation can expose signed negative rates as large positive rates
    // and dwell edits as gaps. Check the selected track before using its segments.
    using Bytes = std::string_view;
    uint64_t field(Bytes data, size_t offset, size_t width = 4) {
        ensure(offset <= data.size() && width <= data.size() - offset, "Short movie field");
        uint64_t value = 0;
        for (size_t i = 0; i < width; ++i)
            value = (value << 8) | static_cast<unsigned char>(data[offset + i]);
        return value;
    }
    template <class Visit> void boxes(Bytes data, Bytes kind, Visit visit) {
        while (!data.empty()) {
            uint64_t size = field(data, 0);
            const size_t header = size == 1 ? 16 : 8;
            if (size == 1)
                size = field(data, 8, 8);
            else if (!size)
                size = data.size();
            ensure(size >= header && size <= data.size(), "Invalid movie box");
            if (kind.empty() || data.substr(4, 4) == kind)
                visit(data.substr(header, size - header));
            data.remove_prefix(size);
        }
    }
    Bytes child(Bytes data, Bytes kind, bool optional = false) {
        Bytes result;
        boxes(data, kind, [&](Bytes box) {
            ensure(!result.data(), "Duplicate movie box");
            result = box;
        });
        ensure(optional || result.data(), "Missing movie box");
        return result;
    }
    using Rational = boost::multiprecision::cpp_rational;
    struct MediaLimit {};
    template <class T> void bounds(const T& width, const T& height) {
        ensure(width > 0 && height > 0, "Invalid media dimensions");
        if (width > 8192 || height > 8192 || width * height > 16777216)
            throw MediaLimit{};
        ensure(std::max(width, height) <= 64 * std::min(width, height), "Unsupported media aspect ratio");
    }
    struct Aperture {
        Rational width, height, x, y;
        bool operator==(const Aperture&) const = default;

        // Enclose the exact edges before converting coordinates to CGFloat.
        CGRect enclosure() const {
            auto ceilPixel = [](const Rational& value) {
                const auto n = unsigned(value);
                return n + (value != n);
            };
            const auto left = unsigned(x), top = unsigned(y);
            return CGRectMake(left, top, ceilPixel(x + width) - left, ceilPixel(y + height) - top);
        }

        CGRect rect() const {
            return CGRectMake(double(x), double(y), double(width), double(height));
        }
    };
    struct SampleGeometry {
        unsigned width, height;
        std::optional<Aperture> crop;
        std::optional<Rational> aspect;
        bool operator==(const SampleGeometry&) const = default;
    };
    // AVFoundation can replace a valid fractional crop touching an edge
    // with the full frame. Keep the source fractions through display rounding.
    SampleGeometry sample_geometry(Bytes table) {
        SampleGeometry geometry{};
        auto descriptions = child(table, "stsd");
        const auto count = field(descriptions, 4);
        size_t seen = 0;
        boxes(descriptions.substr(8), {}, [&](Bytes entry) {
            ++seen;
            // VisualSampleEntry starts with 78 fixed bytes. Legacy QuickTime
            // entries can append a private colour table instead of extensions.
            ensure(entry.size() >= 78, "Short video sample entry");
            auto extensions = entry.substr(78);
            if (field(entry, 74, 2) <= 8 && field(entry, 76, 2) == 0) {
                const auto length = 8 + 8 * (field(extensions, 6, 2) + 1);
                ensure(length <= extensions.size(), "Short video colour table");
                extensions.remove_prefix(length);
            }
            // pasp fields are unsigned. AVFoundation can silently substitute
            // the bitstream aspect if either spacing exceeds INT32_MAX.
            SampleGeometry current{unsigned(field(entry, 24, 2)), unsigned(field(entry, 26, 2)), {}, {}};
            bounds(current.width, current.height);
            if (auto pasp = child(extensions, "pasp", true); pasp.data()) {
                ensure(pasp.size() == 8, "Invalid pixel aspect size");
                const auto h = field(pasp, 0), v = field(pasp, 4);
                if (h && v)
                    current.aspect = Rational(h, v);
            }
            if (auto clap = child(extensions, "clap", true); clap.data()) {
                ensure(clap.size() == 32, "Invalid clean aperture size");
                auto fraction = [&](size_t pos) {
                    const auto n = field(clap, pos), d = field(clap, pos + 4);
                    ensure(d, "Invalid clean aperture denominator");
                    return Rational(pos < 16 ? int64_t(n) : int64_t(int32_t(n)), d);
                };
                auto& crop = current.crop.emplace();
                crop.width = fraction(0);
                crop.height = fraction(8);
                crop.x = (current.width - crop.width) / 2 + fraction(16);
                crop.y = (current.height - crop.height) / 2 + fraction(24);
                ensure(crop.x >= 0 && crop.y >= 0 && crop.x + crop.width <= current.width &&
                           crop.y + crop.height <= current.height,
                       "Invalid clean aperture");
                bounds(crop.width, crop.height);
            }
            if (seen == 1)
                geometry = std::move(current);
            else
                ensure(current == geometry, "Variable video sample geometry");
        });
        ensure(seen && seen == count, "Invalid video sample description count");
        return geometry;
    }
    struct EditClock {
        int64_t start = 0, length = 0, source = 0;
        int32_t movieScale = 0, mediaScale = 0, rate = 0;

        // Compare movie ticks before rounding. Keep the two fractional remainders
        // separate until the last step so even 64-bit edit times fit in 128 bits.
        int64_t presentation(int64_t tick) const {
            if (tick < source)
                return -1;
            const __int128 delta = __int128(tick - source) * 65536;
            const __int128 scale = __int128(mediaScale) * rate;
            if (length && delta * movieScale >= __int128(length) * scale)
                return -1;
            const __int128 a = __int128(start) * 1000000, b = delta * 1000000;
            const auto remainder = (a % movieScale) * scale + (b % scale) * movieScale;
            const auto denominator = scale * movieScale;
            const auto us = a / movieScale + b / scale + (remainder + denominator / 2) / denominator;
            ensure(us <= INT64_MAX, "Invalid presentation timestamp");
            return int64_t(us);
        }
    };
    struct FragmentAnchor {
        int64_t decode, shift;
    };
    int64_t media_tick(CMTime time, int32_t scale) {
        auto tick = CMTimeConvertScale(time, scale, kCMTimeRoundingMethod_Default);
        ensure(CMTIME_IS_NUMERIC(tick) && CMTimeCompare(tick, time) == 0, "Invalid media tick");
        return tick.value;
    }
    // AVFoundation can concatenate fragments, removing tfdt gaps. Bind each
    // base to its first decode sample, not its first B-frame in display order.
    std::vector<FragmentAnchor> fragment_anchors(Bytes file, Bytes trak, AVAssetTrack* track, bool& hybrid) {
        std::vector<FragmentAnchor> anchors;
        auto table = child(child(child(trak, "mdia"), "minf"), "stbl");
        auto sizes = child(table, "stsz", true);
        if (!sizes.data())
            sizes = child(table, "stz2", true);
        uint64_t pending = sizes.data() ? field(sizes, 8) : 0;
        const auto initial = pending;
        uint64_t total = pending;
        AVSampleCursor* cursor = nil;
        boxes(file, "moof", [&](Bytes fragment) {
            boxes(fragment, "traf", [&](Bytes traf) {
                if (field(child(traf, "tfhd"), 4) != uint32_t(track.trackID))
                    return;
                uint64_t count = 0;
                boxes(traf, "trun", [&](Bytes run) {
                    count += field(run, 4);
                    if (total + count > 72000)
                        throw MediaLimit{};
                });
                if (!count)
                    return;
                auto base = child(traf, "tfdt", true);
                if (base.data()) {
                    auto version = field(base, 0, 1);
                    ensure(version <= 1 && base.size() == (version ? 12 : 8), "Invalid fragment time");
                    auto start = field(base, 4, version ? 8 : 4);
                    if (!cursor)
                        cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
                    ensure(cursor && (!pending || [cursor stepInDecodeOrderByCount:pending] == int64_t(pending)),
                           "Missing fragment sample");
                    pending = 0;
                    auto dts = media_tick(cursor.decodeTimeStamp, track.naturalTimeScale);
                    ensure(start <= INT64_MAX && dts >= 0 && (anchors.empty() || dts > anchors.back().decode),
                           "Invalid fragment clock");
                    anchors.push_back({dts, int64_t(start) - dts});
                }
                pending += count;
                total += count;
            });
        });
        hybrid = initial && total > initial;
        return anchors;
    }
    struct VideoClock {
        SampleGeometry geometry{};
        CGSize trackSize{};
        std::vector<FragmentAnchor> anchors;
        bool hybrid = false, hasDependencies = false;

        int64_t shift(AVSampleCursor* cursor, int32_t scale) const {
            if (anchors.empty())
                return 0;
            auto dts = media_tick(cursor.decodeTimeStamp, scale);
            auto next = std::upper_bound(anchors.begin(), anchors.end(), dts,
                                         [](int64_t t, const FragmentAnchor& a) { return t < a.decode; });
            return next == anchors.begin() ? 0 : std::prev(next)->shift;
        }

        std::vector<EditClock> segments;
        std::optional<EditClock> eof;
    };
    VideoClock edit_clocks(NSURL* url, AVAssetTrack* track, NSArray<AVAssetTrackSegment*>* segments) {
        const auto track_id = uint32_t(track.trackID);
        const auto mediaScale = track.naturalTimeScale;
        VideoClock clocks;
        clocks.segments.resize(segments.count);
        __attribute__((objc_precise_lifetime)) NSData* file =
            [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:nil];
        ensure(file.length, "Missing movie");
        Bytes data{static_cast<const char*>(file.bytes), file.length};
        Bytes movie = child(data, "moov");
        const bool fragmented = child(movie, "mvex", true).data();
        Bytes mvhd = child(movie, "mvhd");
        auto wide = field(mvhd, 0, 1);
        auto movieScale = field(mvhd, wide ? 20 : 12);
        ensure(wide <= 1 && movieScale && movieScale <= INT32_MAX && mediaScale > 0, "Invalid movie clock");
        const bool unknownDuration = field(mvhd, wide ? 24 : 16, wide ? 8 : 4) == 0;
        bool found = false;
        boxes(movie, "trak", [&](Bytes trak) {
            Bytes header = child(trak, "tkhd");
            auto version = field(header, 0, 1);
            ensure(version <= 1, "Invalid track version");
            if (field(header, version ? 20 : 12) != track_id)
                return;
            ensure(!found, "Duplicate video track");
            found = true;
            auto table = child(child(child(trak, "mdia"), "minf"), "stbl");
            clocks.geometry = sample_geometry(table);
            const size_t pos = version ? 88 : 76;
            clocks.trackSize = CGSizeMake(field(header, pos) / 65536., field(header, pos + 4) / 65536.);
            clocks.hasDependencies = child(table, "sdtp", true).data();
            if (fragmented)
                clocks.anchors = fragment_anchors(data, trak, track, clocks.hybrid);
            Bytes edits = child(child(trak, "edts", true), "elst", true);
            version = edits.data() ? field(edits, 0, 1) : 0;
            const size_t width = version ? 8 : 4, stride = 2 * width + 4;
            const auto count = edits.data() ? field(edits, 4) : 0;
            ensure(!edits.data() || (version <= 1 && 8 + count * stride == edits.size()), "Invalid edit list");
            if (!count) {
                // With no edit list, fragmented media plays from track time zero.
                // asset.duration can truncate the final sample to whole movie ticks.
                // In a hybrid file mvhd may describe only the initial sample table.
                if ((unknownDuration && fragmented) || clocks.hybrid)
                    clocks.eof = EditClock{0, 0, 0, int32_t(movieScale), mediaScale, 65536};
                return;
            }
            int64_t target = 0;
            size_t index = 0;
            for (size_t i = 8; i < edits.size(); i += stride) {
                auto length = field(edits, i, width);
                ensure(length <= uint64_t(INT64_MAX - target), "Invalid edit duration");
                auto start = target;
                target += int64_t(length);
                auto source = field(edits, i + width, width);
                if (source == (version ? UINT64_MAX : UINT32_MAX))
                    continue; // Empty edit, no sample to play.
                auto rate = field(edits, i + 2 * width);
                ensure(source <= uint64_t(version ? INT64_MAX : INT32_MAX) && rate && rate <= INT32_MAX,
                       "Unsupported video edit");
                // A zero duration is open only for a final media edit in a movie
                // whose duration is determined at EOF. Never extend a closed trim.
                if (!length && !(unknownDuration && i + stride == edits.size()))
                    continue;
                while (index < segments.count && segments[index].empty)
                    ++index;
                ensure(index < segments.count, "Missing video segment");
                auto mapping = segments[index].timeMapping;
                ensure(CMTimeCompare(mapping.target.start, CMTimeMake(start, movieScale)) == 0 &&
                           CMTimeCompare(mapping.source.start, CMTimeMake(source, mediaScale)) == 0,
                       "Inconsistent video segment");
                const EditClock clock{start, int64_t(length), int64_t(source), int32_t(movieScale), mediaScale,
                                      int32_t(rate)};
                clocks.segments[index++] = clock;
                if (!length)
                    clocks.eof = clock;
            }
        });
        ensure(found, "Missing movie track");
        return clocks;
    }
    // Keep all workarounds private to the decoder. Never change source
    // ordinals, timestamps, sample bytes or the identity of the input file.
    struct DecoderSource {
        // AVAssetTrack does not retain its asset. Keep both the file and
        // the asset alive until all images have been generated.
        AVURLAsset* asset = nil;
        std::string path;
        int fd = -1;

        ~DecoderSource() {
            if (fd >= 0) {
                close(fd);
                unlink(path.c_str());
            }
        }

        AVAssetTrack* prepare(NSURL* url, AVAssetTrack* track, const std::vector<bool>& open,
                              bool hybrid, CGSize raster) {
            __attribute__((objc_precise_lifetime)) NSData* file =
                [NSData dataWithContentsOfURL:url options:NSDataReadingMappedIfSafe error:nil];
            require_resource(file != nil, "Video source read");
            Bytes data{static_cast<const char*>(file.bytes), file.length};
            auto write = [&](Bytes box, size_t pos, uint32_t value, size_t width = 4) {
                if (field(box, pos, width) == value)
                    return;
                if (fd < 0) {
                    path = url.URLByDeletingLastPathComponent.fileSystemRepresentation;
                    path += "/ks-video-XXXXXX.mov";
                    fd = mkstemps(path.data(), 4);
                    require_resource(fd >= 0, "Video scratch file");
                    auto handle = [[NSFileHandle alloc] initWithFileDescriptor:fd closeOnDealloc:NO];
                    require_resource([handle writeData:file error:nil], "Video scratch copy");
                }
                const uint32_t be = CFSwapInt32HostToBig(value);
                const auto bytes = reinterpret_cast<const char*>(&be) + 4 - width;
                require_resource(pwrite(fd, bytes, width, box.data() - data.data() + pos) == ssize_t(width),
                                 "Video sample flags");
            };
            auto leading = [&](size_t index) { return index < open.size() && open[index]; };
            const auto trackID = uint32_t(track.trackID);
            auto movie = child(data, "moov");
            size_t index = 0;
            boxes(movie, "trak", [&](Bytes trak) {
                auto header = child(trak, "tkhd");
                if (field(header, field(header, 0, 1) ? 20 : 12) != trackID)
                    return;
                if (raster.width) {
                    // tkhd may contain the truncated display width instead of
                    // the coded width. Leave pasp and the source plan intact.
                    const size_t pos = field(header, 0, 1) ? 88 : 76;
                    write(header, pos, uint32_t(raster.width) << 16);
                    write(header, pos + 4, uint32_t(raster.height) << 16);
                }
                auto table = child(child(child(trak, "mdia"), "minf"), "stbl");
                auto sizes = child(table, "stsz", true);
                if (!sizes.data())
                    sizes = child(table, "stz2", true);
                index = sizes.data() ? field(sizes, 8) : 0;
                auto deps = child(table, "sdtp", true);
                auto sync = child(table, "stss", true);
                if (!sync.data())
                    return;
                const auto count = field(sync, 4);
                ensure(index <= 72000 && count <= index, "Invalid sync count");
                std::vector<bool> independent(index);
                uint32_t kept = 0;
                size_t previous = 0;
                for (size_t i = 0; i < count; ++i) {
                    const auto sample = field(sync, 8 + 4 * i);
                    ensure(sample > previous && sample <= index, "Invalid sync sample");
                    previous = sample;
                    if (!leading(sample - 1)) {
                        independent[sample - 1] = true;
                        write(sync, 8 + 4 * kept++, sample);
                    }
                }
                // Compact in place so all chunk and fragment offsets stay valid.
                write(sync, 4, kept);
                // An exported MOV may mark a dependent sample independent in
                // sdtp even though it is absent from the sync table (stss).
                for (size_t i = 0; i < index && i + 4 < deps.size(); ++i) {
                    const auto value = field(deps, i + 4, 1);
                    if (!independent[i] && (value & 0x30) == 0x20)
                        write(deps, i + 4, value & ~0x20, 1);
                }
            });
            // AVFoundation can fail on the picture after a sync sample
            // marked independent. Clear the redundant dependency hint.
            auto normalize = [&](Bytes box, size_t pos, bool skip = false) {
                auto flags = field(box, pos);
                if ((flags & 0x03010000) == 0x02000000 && (hybrid || skip))
                    flags &= ~0x02000000;
                if (skip)
                    flags |= 0x10000;
                write(box, pos, flags);
            };
            boxes(child(movie, "mvex", true), "trex", [&](Bytes defaults) {
                if (field(defaults, 4) == trackID)
                    normalize(defaults, 20);
            });
            boxes(data, "moof", [&](Bytes fragment) {
                boxes(fragment, "traf", [&](Bytes traf) {
                    auto header = child(traf, "tfhd");
                    if (field(header, 4) != trackID)
                        return;
                    const auto flags = field(header, 0);
                    // tfhd has an optional 64-bit base offset and three optional
                    // 32-bit fields before default_sample_flags.
                    if (flags & 0x20)
                        normalize(header, 8 + (flags & 1 ? 8 : 0) + 4 * std::popcount(flags & 0x1a));
                    boxes(traf, "trun", [&](Bytes run) {
                        const auto mask = field(run, 0), count = field(run, 4);
                        size_t pos = 8 + (mask & 1 ? 4 : 0);
                        if (mask & 4) { // first_sample_flags
                            normalize(run, pos, leading(index));
                            pos += 4;
                        }
                        if (mask & 0x400) { // per-sample flags after duration and size
                            pos += 4 * std::popcount(mask & 0x300);
                            const auto stride = 4 * std::popcount(mask & 0xf00);
                            for (size_t i = 0; i < count; ++i, pos += stride)
                                normalize(run, pos, leading(index + i));
                        }
                        index += count;
                    });
                });
            });
            if (fd < 0)
                return track;
            auto copy = [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:NO relativeToURL:nil];
            asset = [AVURLAsset URLAssetWithURL:copy options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
            auto source = [asset trackWithTrackID:track.trackID];
            ensure(source && [source.mediaType isEqual:AVMediaTypeVideo], "Missing video track");
            return source;
        }
    };
    Rational pixel_aspect(CMVideoFormatDescriptionRef format) {
        auto info = (__bridge NSDictionary*)CMFormatDescriptionGetExtension(
            format, kCMFormatDescriptionExtension_PixelAspectRatio);
        auto h = [info[(__bridge NSString*)kCMFormatDescriptionKey_PixelAspectRatioHorizontalSpacing] longLongValue];
        auto v = [info[(__bridge NSString*)kCMFormatDescriptionKey_PixelAspectRatioVerticalSpacing] longLongValue];
        return h > 0 && v > 0 ? Rational(h, v) : Rational(1);
    }
    int media(bool decode, NSString* path, bool video, int64_t start, int64_t end, bool paired, unsigned gw,
              unsigned gh, bool analyze, gpu::VisionInput* local = nullptr, int lock = -1) {
        auto url = [NSURL fileURLWithPath:path];
        auto file =
            local ? [NSString stringWithUTF8String:local->file.c_str()] : [path stringByAppendingString:@".patches"];
        if (!video) {
            std::unique_ptr<CGImageSource, decltype(&CFRelease)> src(
                CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr), CFRelease);
            ensure(src && CGImageSourceGetCount(src.get()) == 1, "Invalid single image");
            NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src.get(), 0, nullptr));
            unsigned w = [props[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedIntValue];
            unsigned h = [props[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedIntValue];
            bounds(w, h);
            const int orientation = [props[(__bridge NSString*)kCGImagePropertyOrientation] intValue];
            if (orientation >= 5)
                std::swap(w, h);
            if (decode || analyze) {
                const auto extent = analyze ? std::min(1024u, std::max(w, h)) : std::max(w, h);
                NSDictionary* opts = @{
                    (__bridge NSString*)kCGImageSourceCreateThumbnailFromImageAlways : @YES,
                    (__bridge NSString*)kCGImageSourceCreateThumbnailWithTransform : @YES,
                    (__bridge NSString*)kCGImageSourceThumbnailMaxPixelSize : @(extent)
                };
                std::unique_ptr<CGImage, decltype(&CGImageRelease)> img(
                    CGImageSourceCreateThumbnailAtIndex(src.get(), 0, (__bridge CFDictionaryRef)opts), CGImageRelease);
                Converter converter(lock);
                if (analyze) {
                    ensure(img && CGImageGetWidth(img.get()) && CGImageGetHeight(img.get()) &&
                               CGImageGetWidth(img.get()) <= extent && CGImageGetHeight(img.get()) <= extent,
                           "Invalid image preview");
                    unsigned pw = CGImageGetWidth(img.get()), ph = CGImageGetHeight(img.get());
                    auto frame = converter.raster(img.get(), pw, ph);
                    auto n = converter.patches.statistics((__bridge void*)frame->texture);
                    printf("[%u,%u,[0],%d,[%u,%u,%u,%u,%u]]\n", w, h, orientation, pw * ph, n[0], n[1], n[2], n[3]);
                    return 0;
                }
                auto frame = converter.raster(img.get(), w, h);
                if (local) {
                    auto [cols, rows] = ks::image_grid::fit(w, h, {4, 1024});
                    local->h = unsigned(rows * 2);
                    local->w = unsigned(cols * 2);
                    converter.write(file, local->w, local->h, *frame, *frame);
                    return 0;
                }
                converter.write(file, gw, gh, *frame, *frame);
            }
            printf("[%u,%u,[0],%d]\n", w, h, orientation);
            return 0;
        }
        auto asset = [AVURLAsset URLAssetWithURL:url options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
        AVAssetTrack* track = [asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
        ensure(track && !asset.hasProtectedContent, "Video track unavailable");
        auto segments = track.segments;
        const auto clocks = edit_clocks(url, track, segments);
        const auto mediaScale = track.naturalTimeScale;
        // Match the generator's clean aperture and pixel aspect correction before rotation.
        ensure(track.formatDescriptions.count > 0, "Missing video format");
        const auto& geometry = clocks.geometry;
        const auto frame = CGRectMake(0, 0, geometry.width, geometry.height);
        auto aspect = geometry.aspect;
        bool aspectOverride = false;
        CGRect aperture = CGRectZero;
        for (id item in track.formatDescriptions) {
            auto format = (__bridge CMVideoFormatDescriptionRef)item;
            auto coded = CMVideoFormatDescriptionGetDimensions(format);
            bounds(coded.width, coded.height);
            ensure(coded.width == frame.size.width && coded.height == frame.size.height, "Variable coded dimensions");
            const auto fallback = pixel_aspect(format);
            if (geometry.aspect) {
                aspectOverride |= *aspect != fallback;
            } else {
                ensure(!aspect || *aspect == fallback, "Variable pixel aspect");
                aspect = fallback;
            }
            if (!geometry.crop) {
                const auto rect = CMVideoFormatDescriptionGetCleanAperture(format, true);
                ensure(CGRectContainsRect(frame, rect) && !CGRectIsEmpty(rect), "Invalid clean aperture");
                ensure(CGRectIsEmpty(aperture) || CGRectEqualToRect(aperture, rect), "Variable video crop");
                aperture = rect;
            }
        }
        if (geometry.crop)
            aperture = geometry.crop->rect();
        auto unscaled = aperture.size;
        const Rational width = geometry.crop ? geometry.crop->width : Rational(unscaled.width);
        const Rational height = geometry.crop ? geometry.crop->height : Rational(unscaled.height);
        bounds(width, height);
        const Rational displayWidth = width * aspect.value();
        bounds(displayWidth, height);
        const auto display = CGSizeMake(double(displayWidth), unscaled.height);
        const auto t = track.preferredTransform;
        ensure(std::isfinite(t.a) && std::isfinite(t.b) && std::isfinite(t.c) && std::isfinite(t.d) &&
                   std::isfinite(t.tx) && std::isfinite(t.ty) && Rational(t.a) * t.d != Rational(t.b) * t.c,
               "Invalid video transform");
        // AVAssetImageGenerator handles orthogonal unit transforms. For other
        // matrices its transformed raster may be cropped to a single diagonal.
        const bool orthogonal = (t.b == 0 && t.c == 0 && std::abs(t.a) == 1 && std::abs(t.d) == 1) ||
                                (t.a == 0 && t.d == 0 && std::abs(t.b) == 1 && std::abs(t.c) == 1);
        const auto enclosure = geometry.crop ? geometry.crop->enclosure() : CGRectIntegral(aperture);
        const TrackDrawing drawing{display, t, aperture, enclosure, frame};
        const bool hdr = [track hasMediaCharacteristic:AVMediaCharacteristicContainsHDRVideo];
        // Apply the track's exact 16.16 coefficients before rounding either axis.
        // Check the actual integer allocation against the same limits as the parent.
        const Rational dx = Rational(std::abs(t.a)) * displayWidth + Rational(std::abs(t.c)) * height;
        const Rational dy = Rational(std::abs(t.b)) * displayWidth + Rational(std::abs(t.d)) * height;
        bounds(dx, dy);
        const unsigned w = unsigned(dx + Rational(1, 2)), h = unsigned(dy + Rational(1, 2));
        bounds(w, h);
        const bool encoded = !CGSizeEqualToSize(clocks.trackSize, frame.size) ||
                             !CGRectEqualToRect(frame, aperture) || *aspect != 1 || aspectOverride;
        const bool applyTransform = orthogonal && !encoded;
        if (applyTransform)
            unscaled = CGSizeMake(w, h);
        auto micros = [](CMTime t) { return CMTimeConvertScale(t, 1000000, kCMTimeRoundingMethod_Default).value; };
        auto resolveInterval = [&](int64_t duration) {
            if (duration > 600000000)
                throw MediaLimit{};
            if (end < 0)
                end = duration;
            ensure(start >= 0 && start < end && end <= duration, "Video interval");
        };
        if (!clocks.eof)
            resolveInterval(micros(asset.duration));
        auto cursor = [track makeSampleCursorWithPresentationTimeStamp:kCMTimeZero];
        ensure(cursor != nil, "Video has no sample cursor");
        const auto bytes = std::filesystem::file_size(path.fileSystemRepresentation);
        struct Sample {
            CMTime pts;
            int64_t us;
            size_t source, segment;
        };
        std::vector<Sample> samples;
        std::vector<CMTime> sourceTimes;
        CMTime tail = kCMTimeInvalid;
        int64_t lastTick = 0;
        std::vector<CMTime> sync;
        std::vector<int64_t> leadingDTS;
        int64_t latestDTS = INT64_MIN;
        do {
            auto t = cursor.presentationTimeStamp;
            if (sourceTimes.size() >= 72000)
                throw MediaLimit{};
            ensure(CMTIME_IS_NUMERIC(t), "Invalid video time");
            // A fast-start movie can retain a complete sample table after
            // truncation. Reject known out-of-file ranges before asking the
            // generator for pixels. Non-contiguous samples have offset -1.
            const auto range = cursor.currentSampleStorageRange;
            if (range.offset >= 0) {
                ensure(range.length >= 0 && uint64_t(range.offset) <= bytes &&
                           uint64_t(range.length) <= bytes - uint64_t(range.offset),
                       "Truncated video sample");
            }
            // Keep the decoder's local time for seeking and sync ranges.
            // Apply the fragment displacement exactly once to the movie clock.
            const auto shift = clocks.shift(cursor, mediaScale);
            const auto adjusted = __int128(media_tick(t, mediaScale)) + shift;
            ensure(adjusted >= INT64_MIN && adjusted <= INT64_MAX &&
                       (clocks.anchors.empty() || sourceTimes.empty() || adjusted > lastTick),
                   "Invalid fragment presentation order");
            lastTick = int64_t(adjusted);
            sourceTimes.push_back(t);
            tail = cursor.currentSampleDuration;
            // A leading picture is presented before its random access point
            // but decoded after it. Seeking at that point loses the picture.
            bool key = cursor.currentSampleSyncInfo.sampleIsFullSync;
            if (CMTIME_IS_NUMERIC(cursor.decodeTimeStamp)) {
                auto dts = media_tick(cursor.decodeTimeStamp, mediaScale);
                if (key && dts < latestDTS) {
                    if (decode)
                        leadingDTS.push_back(dts);
                    key = false;
                }
                latestDTS = std::max(latestDTS, dts);
            }
            for (NSUInteger index = 0; index < segments.count; ++index) {
                AVAssetTrackSegment* segment = segments[index];
                const auto mapping = segment.timeMapping;
                if (segment.empty)
                    continue;
                const auto& clock = clocks.segments[index];
                // AVFoundation rounds scaled durations and mapped PTS to nanoseconds.
                // Use that mapping only for decoding when an exact edit is available.
                auto us = clock.rate ? clock.presentation(lastTick) : -1;
                if ((clock.rate && us < 0) || (!clock.rate && !CMTimeRangeContainsTime(mapping.source, t)))
                    continue;
                auto pts = CMTimeMapTimeFromRangeToRange(t, mapping.source, mapping.target);
                ensure(CMTIME_IS_NUMERIC(pts), "Invalid mapped video time");
                if (key) {
                    if (sync.size() >= 72000)
                        throw MediaLimit{};
                    sync.push_back(pts);
                }
                if (!clock.rate)
                    us = micros(CMTimeAdd(pts, CMTimeMake(shift, mediaScale)));
                if (us >= start && (end < 0 || us < end)) {
                    if (samples.size() >= 72000)
                        throw MediaLimit{};
                    samples.push_back({pts, us, sourceTimes.size() - 1, index});
                }
            }
        }
        while ([cursor stepInPresentationOrderByCount:1] == 1);
        if (clocks.eof) {
            // AVFoundation may expose an open edit at unit speed. Its mapping
            // still locates the pixels, but the declared rate sets movie time.
            ensure(CMTIME_IS_NUMERIC(tail) && tail.value > 0, "Missing final sample duration");
            const auto stop = __int128(lastTick) + media_tick(tail, mediaScale);
            ensure(stop <= INT64_MAX && stop > clocks.eof->source, "Invalid presentation end");
            resolveInterval(clocks.eof->presentation(int64_t(stop)));
            std::erase_if(samples, [&](const Sample& sample) { return sample.us >= end; });
        }
        // The cursor already visits each segment's frames in presentation order.
        std::stable_sort(samples.begin(), samples.end(),
                         [](const auto& a, const auto& b) { return a.segment < b.segment; });
        ensure(!samples.empty(), "Empty video interval");
        std::vector<int64_t> pts;
        for (auto& sample : samples)
            pts.push_back(sample.us);
        const auto slots = ks::video_slots(pts, end - start, paired, 33554432ull / (uint64_t(w) * h));
        const unsigned frames = unsigned(slots.size());
        if (uint64_t(w) * h * ((frames + 1) & ~1u) > 67108864)
            throw MediaLimit{};
        // A retimed boundary can round down to the preceding source frame.
        // Composition generators can still report the requested time in that case.
        // Seek inside the sample, independently of interval and slot selection.
        auto seekTime = [&](const Sample& sample) {
            auto mapping = segments[sample.segment].timeMapping;
            if (CMTimeCompare(mapping.source.duration, mapping.target.duration) == 0)
                return sample.pts;
            auto first = sourceTimes[sample.source];
            auto stop = CMTimeRangeGetEnd(mapping.source);
            if (sample.source + 1 < sourceTimes.size())
                stop = CMTimeMinimum(stop, sourceTimes[sample.source + 1]);
            else if (CMTIME_IS_NUMERIC(tail) && tail.value > 0)
                stop = CMTimeMinimum(stop, CMTimeAdd(first, tail));
            ensure(CMTimeCompare(first, stop) < 0, "Empty video sample");
            auto mid = CMTimeAdd(first, CMTimeMultiplyByRatio(CMTimeSubtract(stop, first), 1, 2));
            auto seek = CMTimeMapTimeFromRangeToRange(mid, mapping.source, mapping.target);
            auto back = CMTimeMapTimeFromRangeToRange(seek, mapping.target, mapping.source);
            ensure(CMTimeRangeContainsTime(mapping.target, seek) && CMTIME_IS_NUMERIC(back) &&
                       CMTimeCompare(first, back) <= 0 && CMTimeCompare(back, stop) < 0,
                   "Invalid video sample mapping");
            return seek;
        };
        std::vector<CMTime> seeks;
        // Select only the sync intervals containing requested frames. Preserve
        // presentation times across gaps so the exact-time check remains valid.
        const auto earlier = [](CMTime a, CMTime b) { return CMTimeCompare(a, b) < 0; };
        std::sort(sync.begin(), sync.end(), earlier);
        std::vector<CMTimeRange> ranges;
        for (auto slot : slots) {
            auto t = samples[slot].pts;
            auto next = std::upper_bound(sync.begin(), sync.end(), t, earlier);
            auto begin = next == sync.begin() ? track.timeRange.start : *std::prev(next);
            auto stop = next == sync.end() ? CMTimeRangeGetEnd(track.timeRange) : *next;
            auto seek = seekTime(samples[slot]);
            ensure(!earlier(t, begin) && !earlier(seek, t) && earlier(seek, stop), "Invalid sync interval");
            seeks.push_back(seek);
            if (ranges.empty() || earlier(CMTimeRangeGetEnd(ranges.back()), begin)) {
                ranges.push_back(CMTimeRangeFromTimeToTime(begin, stop));
            } else {
                ranges.back() = CMTimeRangeGetUnion(ranges.back(), CMTimeRangeFromTimeToTime(begin, stop));
            }
        }
        DecoderSource decoder;
        AVAssetImageGenerator* gen = nil;
        if (decode) {
            std::vector<bool> open;
            if (!leadingDTS.empty()) {
                std::sort(leadingDTS.begin(), leadingDTS.end());
                auto scan = [track makeSampleCursorAtFirstSampleInDecodeOrder];
                ensure(scan, "Missing decode cursor");
                do {
                    ensure(open.size() < sourceTimes.size(), "Invalid decode count");
                    auto dts = media_tick(scan.decodeTimeStamp, mediaScale);
                    open.push_back(std::binary_search(leadingDTS.begin(), leadingDTS.end(), dts));
                } while ([scan stepInDecodeOrderByCount:1] == 1);
                ensure(open.size() == sourceTimes.size(), "Incomplete decode order");
            }
            auto source = clocks.hybrid || clocks.hasDependencies || !open.empty() || encoded
                              ? decoder.prepare(url, track, open, clocks.hybrid, encoded ? frame.size : CGSizeZero)
                              : track;
            auto selection = [AVMutableComposition composition];
            auto videoTrack = [selection addMutableTrackWithMediaType:AVMediaTypeVideo
                                                     preferredTrackID:kCMPersistentTrackID_Invalid];
            for (auto range : ranges) {
                ensure([videoTrack insertTimeRange:range ofTrack:source atTime:range.start error:nil],
                       "Video sync range");
                if (std::getenv("KS_VISION_AUDIT"))
                    fprintf(stderr, "video range_us=%lld..%lld\n", (long long)micros(range.start),
                            (long long)micros(CMTimeRangeGetEnd(range)));
            }
            videoTrack.preferredTransform = track.preferredTransform;
            gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:selection];
            gen.appliesPreferredTrackTransform = applyTransform;
            gen.apertureMode = encoded ? AVAssetImageGeneratorApertureModeEncodedPixels
                                       : AVAssetImageGeneratorApertureModeCleanAperture;
            if (@available(macOS 15.0, *)) {
                gen.dynamicRangePolicy = hdr ? AVAssetImageGeneratorDynamicRangePolicyForceSDR
                                             : AVAssetImageGeneratorDynamicRangePolicyMatchSource;
            }
            gen.requestedTimeToleranceBefore = gen.requestedTimeToleranceAfter = kCMTimeZero;
        }
        auto converter = decode ? std::make_unique<Converter>(lock) : nullptr;
        VideoPatches completed;
        if (decode)
            completed.files.reserve((frames + 1) / 2);
        std::shared_ptr<Frame> previous, current;
        for (unsigned i = 0; i < frames; ++i) @autoreleasepool {
            auto t = seeks[i];
            if (decode) {
                if (!i || slots[i] != slots[i - 1]) {
                    CMTime actual = t;
                    std::unique_ptr<CGImage, decltype(&CGImageRelease)> img(
                        [gen copyCGImageAtTime:t actualTime:&actual error:nil],
                        CGImageRelease);
                    if (img && std::getenv("KS_VISION_AUDIT"))
                        fprintf(stderr, "video raster=%zux%zu pts_us=%lld seek_us=%lld\n", CGImageGetWidth(img.get()),
                                CGImageGetHeight(img.get()), (long long)samples[slots[i]].us,
                                (long long)micros(actual));
                    ensure(img && CMTimeCompare(actual, t) == 0, "Sample time mismatch");
                    current.reset(); // previous retains the first half of an unfinished pair.
                    current = converter->raster(img.get(), w, h, unscaled, applyTransform ? nullptr : &drawing);
                }
                if (i % 2 == 0)
                    previous = current;
                if (i % 2 || i + 1 == frames) {
                    auto group = [file stringByAppendingFormat:@".%u", i / 2];
                    std::string name(group.fileSystemRepresentation);
                    converter->write(group, gw, gh, *previous, *current);
                    completed.files.push_back(std::move(name));
                    previous.reset();
                }
            }
        }
        completed.files.clear();
        printf("[%u,%u,[", w, h);
        for (unsigned i = 0; i < frames; ++i)
            printf("%s%lld", i ? "," : "", static_cast<long long>(samples[slots[i]].us));
        printf("],%s,[", slots.size() > samples.size() ? "true" : "false");
        for (unsigned i = 0; i < frames; ++i)
            printf("%s%zu", i ? "," : "", samples[slots[i]].source);
        // A display transform can shrink a full coded or aspect-corrected raster.
        const auto rasterPixels = std::max(frame.size.width * frame.size.height,
                                           std::round(display.width) * std::round(display.height));
        printf("],%d,[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g],%lld,%lld,\"%s\",%zu,%.0f]\n", track.trackID, t.a, t.b, t.c, t.d,
               t.tx, t.ty, static_cast<long long>(start), static_cast<long long>(end),
               hdr ? "hdr-to-sdr-v1" : "sdr-v1", samples.size(), rasterPixels);
        return 0;
    }
} // namespace
gpu::VisionInput prepare_local_image(const std::string& path, const std::string& output) {
    @autoreleasepool {
        gpu::VisionInput input{output, 0, 0};
        try {
            media(true, [NSString stringWithUTF8String:path.c_str()], false, 0, 0, false, 0, 0, false, &input);
        }
        catch (const MediaLimit&) {
            throw std::runtime_error("Image exceeds decoder limits");
        }
        return input;
    }
}

int media_command(int argc, char** argv) {
    if (argc < 7 || strcmp(argv[1], "--media-worker"))
        return -1;
    bool decode = !strcmp(argv[2], "decode");
    int count = argc - (decode ? 2 : 0);
    if (count != 7 && count != 8)
        return -1;
    @autoreleasepool {
        try {
            const auto lock = std::getenv("KS_WORKER_LOCK");
            return media(!strcmp(argv[2], "decode"), [NSString stringWithUTF8String:argv[3]], !strcmp(argv[4], "video"),
                         std::stoll(argv[5]), std::stoll(argv[6]), count == 8 && !strcmp(argv[7], "paired"),
                         decode ? std::stoul(argv[count]) : 0, decode ? std::stoul(argv[count + 1]) : 0,
                         !decode && count == 8 && !strcmp(argv[7], "statistics"), nullptr,
                         lock ? std::stoi(lock) : -1);
        }
        catch (const gpu::PatchEncoder::DeviceLimit&) {
            puts("media_device_limit");
            return 3;
        }
        catch (const MediaLimit&) {
            puts("media_limit");
            return 2;
        }
        catch (const InvalidMedia&) {
            puts("media_invalid");
            return 2;
        }
        catch (const std::exception&) {
            puts("media_unavailable");
            return 3;
        }
    }
}
} // namespace engine::cli
