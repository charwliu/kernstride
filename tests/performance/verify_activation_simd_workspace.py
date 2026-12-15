"""Focused independent CPU reader for the empty-context SIMD guard regression.

Explicitly reviewed activation_simd_workspace.cpp's new schema. No producer or
production CPU quantizer is imported. The fixed dyadic fixtures admit exact
integer RNE reconstruction of all Q8 bytes; this is not a general Q8 or external
model oracle. Source/build/runtime/PIDs and original collector guards belong to
the outer. This reader neither invokes a model/SDK nor accepts the FFN API.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

SCHEMA = 'activation-simd-workspace-v1'
WORKSPACE = Path(os.environ.get('KS_REFERENCE_WORKSPACE') or Path(__file__).resolve().parents[2]).resolve()
BASE = WORKSPACE / '.reference-artifacts'
BUILD = BASE / 'worktrees/engine-qwen-ffn-workspace-v2/build-ffn-workspace-v2'
CACHES = (('cache0', 0), ('cache8', 8388608))
KINDS = (('q80', 32, 34), ('q8k', 256, 292))
BLOCKS = (1, 3, 65)
ERROR = 'SIMD activation requires empty healthy unfused context'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def exact(actual, expected, label='exact'):
    need(type(actual) is type(expected), label + ': type')
    if type(expected) is dict:
        need(actual.keys() == expected.keys(), label + ': keys')
        for key in expected:
            exact(actual[key], expected[key], label + '/' + key)
    elif type(expected) is list:
        need(len(actual) == len(expected), label + ': length')
        for left, right in zip(actual, expected, strict=True):
            exact(left, right, label)
    else:
        need(actual == expected, label + ': value')


def unique(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def no_decimal(value):
    raise ValueError('noninteger/nonfinite JSON number: ' + value)


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_float=no_decimal, parse_constant=no_decimal)


def lexical(path):
    path = Path(path).absolute()
    need('..' not in path.parts, 'parent traversal refused')
    return path


def stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def parents(path):
    result = []
    path = lexical(path)
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        need(stat.S_ISDIR(info.st_mode), 'ordinary directory; no symlink ancestors')
        result.append((str(part), info.st_dev, info.st_ino, info.st_mode))
    return tuple(result)


def read_owned(path, maximum=1 << 20):
    """Same FD/path/ancestor guard, complete bounded read, primary-error close."""
    path = lexical(path)
    ancestry = parents(path.parent)
    first = path.lstat()
    need(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and 0 <= first.st_size <= maximum,
         'bounded ordinary single-link evidence')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    primary, pieces, count = None, [], 0
    try:
        need(stamp(first) == stamp(os.fstat(fd)), 'open FD guard')
        while block := os.read(fd, 65536):
            count += len(block)
            need(count <= first.st_size, 'evidence grew')
            pieces.append(block)
        need(count == first.st_size and stamp(first) == stamp(os.fstat(fd)) == stamp(path.lstat())
             and ancestry == parents(path.parent), 'complete FD/path/ancestor read guard')
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            os.close(fd)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note('Secondary focused evidence close: ' + repr(error))
    return b''.join(pieces), stamp(first)


def tree(root):
    root = lexical(root)
    ancestry = parents(root)
    result = {}
    for name, _ in CACHES:
        directory = root / name
        parents(directory)
        result[name] = stamp(directory.lstat())
        with os.scandir(directory) as entries:
            for entry in entries:
                info = (directory / entry.name).lstat()
                need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'ordinary capture leaf')
                result[name + '/' + entry.name] = stamp(info)
    with os.scandir(root) as entries:
        names = {entry.name for entry in entries}
    exact(names, {'cache0', 'cache8', 'manifest.json'}, 'capture root closed set')
    manifest = (root / 'manifest.json').lstat()
    need(stat.S_ISREG(manifest.st_mode) and manifest.st_nlink == 1, 'ordinary manifest')
    result['manifest.json'] = stamp(manifest)
    expected = {'cache0', 'cache8', 'manifest.json'} | {
        name + f'/{kind}-{blocks}-{suffix}' for name, _ in CACHES for kind, _, _ in KINDS
        for blocks in BLOCKS for suffix in ('input.f32', 'CPU.bin', 'actual.bin')}
    exact(set(result), expected, 'all capture files and directories')
    need(ancestry == parents(root), 'capture ancestor guard')
    return result


class Reads:
    def __init__(self):
        self.identities, self.nodes, self.trees = {}, {}, {}

    def read(self, path):
        path = lexical(path)
        raw, node = read_owned(path)
        identity = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if str(path) in self.identities:
            exact(identity, self.identities[str(path)], 'repeated semantic SHA')
            exact(node, self.nodes[path], 'repeated semantic node')
        self.identities[str(path)] = identity
        self.nodes[path] = node
        return raw

    def closed(self, path):
        self.trees[lexical(path)] = tree(path)

    def __enter__(self):
        return self

    def __exit__(self, kind, primary, traceback):
        try:
            for path in list(self.nodes):
                self.read(path)
            for path, original in self.trees.items():
                exact(tree(path), original, 'final closed tree/node guard')
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note('Secondary focused read-after guard: ' + repr(error))
        return False


def fixture(kind, blocks):
    """All F32 words reconstructed, including alternating signed-zero blocks."""
    need(type(kind) is str and kind in ('q80', 'q8k') and type(blocks) is int and blocks in BLOCKS,
         'explicit quantization fixture')
    width = 32 if kind == 'q80' else 256
    raw, numerators = bytearray(), []
    for block in range(blocks):
        values = [((index + block * 7) % 61) - 30 for index in range(width)]
        if block % 3 == 1:
            values = [0] * width
            raw.extend(b''.join(struct.pack('<I', 0x80000000 if index % 2 else 0) for index in range(width)))
        else:
            values[7] = -256 if block % 2 else 256
            values[-1] = -values[7]
            raw.extend(b''.join(struct.pack('<f', value / 128) for value in values))
        numerators.append(values)
    return bytes(raw), numerators


def rne(numerator, denominator):
    need(type(numerator) is int and type(denominator) is int and denominator > 0, 'integer RNE operands')
    value, remainder = divmod(abs(numerator), denominator)
    value += 2 * remainder > denominator or (2 * remainder == denominator and value % 2 == 1)
    return -value if numerator < 0 else value


def quantized_fixture(kind, blocks):
    """Exact fixed-fixture arithmetic; no call to a production quantizer.

    Nonzero block absmax is 2. Q8_0 inverse is exactly F32 127/2;
    Q8_K inverse is +/-127/2, determined by the FIRST absmax at lane7.
    Therefore every code is RNE(integer*127/256). Scale 2/127 rounds
    to F16 0x2408 or F32 0x3c810204 (signed for Q8_K). Zero blocks
    have all-positive-zero scale/codes/sums despite signed-zero input.
    """
    _, values = fixture(kind, blocks)
    output = bytearray()
    for block, row in enumerate(values):
        if block % 3 == 1:
            output.extend(bytes(34 if kind == 'q80' else 292))
            continue
        sign = 1 if kind == 'q80' or row[7] < 0 else -1
        codes = [rne(value * 127 * sign, 256) for value in row]
        if kind == 'q80':
            output.extend(struct.pack('<H', 0x2408))
        else:
            output.extend(struct.pack('<I', 0x3c810204 | (0x80000000 if sign < 0 else 0)))
        output.extend(struct.pack('<' + 'b' * len(codes), *codes))
        if kind == 'q8k':
            output.extend(struct.pack('<16h', *(sum(codes[start:start + 16]) for start in range(0, 256, 16))))
    return bytes(output)


def enable(stage, cache, before, success, charge=0):
    return dict(stage=stage, success=success, activation_simd_before=before,
        activation_simd_after=before or success, resident_before=cache + charge, resident_after=cache + charge,
        healthy_after=True, SDK_command_requests=0, SDK_buffer_requests=0,
        error=None if success else dict(code='invalid_argument', message=ERROR))


def release(stage, cache):
    return dict(stage=stage + '-resources-released', vector_bytes=292, parameter_bytes=256,
        vector_upload_SDK_commands=0, vector_upload_SDK_buffers=1,
        parameter_upload_SDK_commands=0, parameter_upload_SDK_buffers=1, actual_resident_after_release=cache)


def expected_checks(cache):
    return [enable('cold-enable', cache, False, True),
        enable('enabled-active-vector', cache, True, False, 292),
        enable('enabled-active-parameters', cache, True, False, 256), release('enabled', cache),
        enable('enabled-released-idle', cache, True, True),
        enable('disabled-active-vector', cache, False, False, 292),
        enable('disabled-active-parameters', cache, False, False, 256), release('disabled', cache),
        enable('disabled-released-idle', cache, False, True), enable('reborrow-released-idle', cache, True, True)]


def review_capture(reads, capture):
    root = lexical(capture)
    reads.closed(root)
    manifest = decode(reads.read(root / 'manifest.json'))
    modes = []
    for name, cache in CACHES:
        quantization = []
        for kind, width, stride in KINDS:
            for blocks in BLOCKS:
                stem = f'{kind}-{blocks}'
                input_raw = reads.read(root / name / (stem + '-input.f32'))
                exact(input_raw, fixture(kind, blocks)[0], 'all deterministic finite input F32 bits')
                expected = quantized_fixture(kind, blocks)
                exact(reads.read(root / name / (stem + '-CPU.bin')), expected, 'complete saved CPU quantization bytes')
                exact(reads.read(root / name / (stem + '-actual.bin')), expected, 'complete actual SIMD quantization bytes')
                quantization.append(dict(name=stem, blocks=blocks, input_elements=width * blocks,
                    output_bytes=stride * blocks, full_CPU_bytes_equal=True, SDK_command_requests=1,
                    original_status=4, original_error=None, original_command_retained=True))
        modes.append(dict(name=name, workspace_cache_budget_bytes=cache, actual_initial_resident=cache,
            checks=expected_checks(cache), same_length_reborrow=dict(elements=73, SDK_buffer_requests=0 if cache else 1,
                SDK_command_requests=0, cached_reborrow_observed=bool(cache), resident_after_release=cache),
            quantization=quantization, final_resident=cache, final_healthy=True, final_activation_simd=True))
    exact(manifest, dict(schema=SCHEMA, complete=True, production_build=str(BUILD), budget_bytes=33554432,
        modes=modes, whole_model=False, performance_acceptance=False,
        CPU_reference='original production CPU Q8; not independent external oracle',
        observation_scope='current-thread original public commandBuffer and newBufferWithLength:options:; forwarding unchanged'),
        'independent focused root/mode/check/SDK contract')
    return dict(cache_modes=2, ordered_check_rows=20, enable_API_calls=16, enable_successes=8, active_resource_refusals=8,
        complete_quantization_outputs=12, input_F32_words=39744, actual_quantization_bytes=44988,
        quantization_SDK_commands=12, enable_SDK_commands=0, reborrow_buffer_requests=[1, 0],
        fixed_fixture_integer_RNE_reconstruction=True, general_quantizer_oracle=False,
        actual_physical_memory_peak_verified=False, failed_context_fused_or_active_submission_cases_covered=False,
        FFN_workspace_factory_acceptance=False, whole_model_acceptance=False, performance_acceptance=False)


def audit(root):
    root = lexical(root)
    with Reads() as reads:
        results = {name: review_capture(reads, root / name) for name in ('normal', 'validation')}
    return dict(schema='activation-simd-workspace-independent-content-v1', captures=results,
        semantic_reads=reads.identities, complete_semantic_read_after_guards=True,
        source_build_runtime_original_terminals_verified_by_this_function=False,
        whole_model_acceptance=False, FFN_workspace_factory_acceptance=False, performance_acceptance=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
