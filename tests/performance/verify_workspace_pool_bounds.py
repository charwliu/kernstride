"""Independent generic-pool component reader; never executes producer/SDK/model.

All70 observation slots, SDK parameters, active pointer relationships, logical
charges and16 complete arrays are independently prescribed here. Expectations
are never taken from producer expected_* or all_bits flags. Current artifacts
have zero constructor allocation requests; that is an artifact-specific check,
not a general claim about SDK initialization. Source/build/provider identity and
original terminals are separate outer obligations. No Muse/Session acceptance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

WORKSPACE = Path(os.environ.get('KS_REFERENCE_WORKSPACE') or Path(__file__).resolve().parents[2]).resolve()
BASE = WORKSPACE / '.reference-artifacts'
WORK = BASE / 'worktrees/engine-qwen-ffn-workspace-resource'
RUNTIME = BASE / 'worktrees/engine-qwen-ffn-workspace-v2/build-ffn-workspace-v2'
CAPTURE = BASE / 'gpu-p0-current/workspace-pool-bounds'
SCHEMA = 'workspace-pool-bounds-v1'
CACHE = 8388608
BUDGET = 33554432
SHADER = 'ca50ec1a3fc2c2214a0aec72720ba2d819c743e4d4142b193be72f90c57a0bb2'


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


def uint(value, positive=False):
    need(type(value) is int and int(positive) <= value < 1 << 64, 'bounded exact unsigned integer')
    return value


def unique(pairs):
    value = {}
    for key, item in pairs:
        need(key not in value, 'duplicate JSON key')
        value[key] = item
    return value


def invalid(value):
    raise ValueError('noninteger/nonfinite JSON: ' + value)


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_float=invalid, parse_constant=invalid)


def absolute(path):
    path = Path(path).absolute()
    need('..' not in path.parts, 'parent traversal')
    return path


def stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def parents(path):
    result = []
    path = absolute(path)
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        need(stat.S_ISDIR(info.st_mode), 'ordinary directory without symlink ancestors')
        result.append((str(part), info.st_dev, info.st_ino, info.st_mode))
    return tuple(result)


def owned(path, maximum=16 << 20):
    path = absolute(path)
    ancestry, before = parents(path.parent), path.lstat()
    need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and 0 <= before.st_size <= maximum,
         'bounded ordinary single-link evidence')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    primary, parts, size = None, [], 0
    try:
        need(stamp(before) == stamp(os.fstat(fd)), 'open FD guard')
        while part := os.read(fd, 65536):
            size += len(part)
            need(size <= before.st_size, 'evidence grew')
            parts.append(part)
        need(size == before.st_size and stamp(before) == stamp(os.fstat(fd)) == stamp(path.lstat())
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
            primary.add_note('Secondary pool evidence close: ' + repr(error))
    return b''.join(parts), stamp(before)


class Reads:
    def __init__(self):
        self.identities, self.nodes, self.trees = {}, {}, {}

    def read(self, path):
        path = absolute(path)
        raw, node = owned(path)
        identity = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if str(path) in self.identities:
            exact(identity, self.identities[str(path)], 'repeated semantic SHA')
            exact(node, self.nodes[path], 'repeated semantic node')
        self.identities[str(path)], self.nodes[path] = identity, node
        return raw

    def document(self, path):
        return decode(self.read(path))

    def closed(self, path):
        self.trees[absolute(path)] = closed_tree(path)

    def __enter__(self):
        return self

    def __exit__(self, kind, primary, traceback):
        try:
            for path in list(self.nodes):
                self.read(path)
            for path, tree in self.trees.items():
                exact(closed_tree(path), tree, 'final closed capture tree')
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note('Secondary pool read-after guard: ' + repr(error))
        return False


def plan():
    """Independent ordered configurations, request windows, ledger and errors."""
    rows = []
    def req(name, count, width=0, metadata_count='actual'):
        rows.append(('request', name, count, width, count if metadata_count == 'actual' else None))
    def ledger(name, charge):
        rows.append(('ledger', name, charge))
    def create(name, budget=BUDGET):
        rows.append(('configuration', name + '-configuration', budget))
        req(name + '-create', 0, metadata_count=None)
        ledger(name + '-initial', CACHE)
    def snapshot(name):
        req(name + '-download', 0)
    def refusal(name, charge):
        req(name, 0)
        rows.append(('error', name + '-Result', 'Metal resident vector budget'))
        ledger(name + '-unchanged', charge)
    create('slots')
    req('slots-cold-513-held', 513, 4); ledger('slots-cold-active', CACHE + 513 * 4)
    ledger('slots-released', CACHE); req('slots-first-512-reborrow', 0)
    ledger('slots-first-512-active', CACHE + 512 * 4); req('slots-513th-reborrow', 1, 4)
    ledger('slots-513-warm-active', CACHE + 513 * 4); ledger('slots-final', CACHE)
    create('bytes')
    req('bytes-cold-first', 1, CACHE); req('bytes-cold-second', 1, CACHE)
    ledger('bytes-two-cold-held', 3 * CACHE)
    snapshot('bytes-cold-first'); snapshot('bytes-cold-second'); ledger('bytes-released', CACHE)
    req('bytes-first-reborrow', 0); req('bytes-second-reborrow', 1, CACHE)
    ledger('bytes-two-warm-held', 3 * CACHE)
    snapshot('bytes-warm-first-after-second'); snapshot('bytes-warm-second'); ledger('bytes-final', CACHE)
    create('owners')
    req('owners-initial', 1, 16); req('owners-held-owner-not-idle', 1, 16)
    snapshot('owners-old-after-peer'); snapshot('owners-peer'); ledger('owners-two-held', CACHE + 32)
    req('owners-same-length-hit', 0); snapshot('owners-hit-before-release')
    req('owners-different-length-miss', 1, 12); req('owners-idle-exact-length-survives', 0)
    ledger('owners-old-short-new-held', CACHE + 16 + 12 + 16)
    snapshot('owners-old-final'); snapshot('owners-short-final'); snapshot('owners-new-final'); ledger('owners-final', CACHE)
    req('budget-cache-exceeds-total', 0)
    rows.append(('error', 'budget-create-Result', 'Metal workspace cache budget'))
    create('budget-reserved-only', CACHE); refusal('budget-no-active-room', CACHE)
    create('budget', CACHE + 8)
    req('budget-first-four', 1, 4); req('budget-second-four', 1, 4)
    ledger('budget-exact-full', CACHE + 8); refusal('budget-third-four-refused', CACHE + 8)
    snapshot('budget-first-after-refusal'); snapshot('budget-second-after-refusal')
    req('budget-hit-still-charged', 0); ledger('budget-hit-full', CACHE + 8)
    refusal('budget-eight-refused', CACHE + 8)
    snapshot('budget-old-final'); snapshot('budget-new-final'); ledger('budget-final', CACHE)
    need(len(rows) == 70, 'independent seventy-slot plan')
    return rows


def observations(rows):
    specs = plan()
    need(type(rows) is list and len(rows) == len(specs), 'complete ordered observations')
    allocations, devices = {}, {}
    for row, spec in zip(rows, specs, strict=True):
        kind, stage, value = spec[:3]
        if kind == 'configuration':
            expected = dict(stage=stage, budget_bytes=value, cache_bytes=CACHE, success=True)
        elif kind == 'ledger':
            expected = dict(stage=stage, resident_bytes=value, expected_resident_bytes=value,
                            failed=False, activation_simd=False, fused_guards=False)
        elif kind == 'error':
            expected = dict(stage=stage, success=False, error_code=6, error_message=value)
        else:
            _, _, count, width, metadata_count = spec
            need(type(row) is dict and type(row.get('requests')) is list and len(row['requests']) == count,
                 'all actual SDK requests at ' + stage)
            requests = []
            for index, raw in enumerate(row['requests']):
                need(type(raw) is dict, 'SDK request object')
                device = uint(raw['device_address'], True)
                address = uint(raw['SDK_returned_address'], True)
                context = stage.split('-')[0]
                if context in devices:
                    exact(device, devices[context], 'same executor SDK device')
                devices[context] = device
                requests.append(dict(ordinal=index + 1, device_address=device, requested_bytes=width,
                    resource_options=512, SDK_call_returned=True, SDK_returned_address=address,
                    SDK_returned_nil=False, SDK_returned_length=width, SDK_storage_mode=0, SDK_hazard_tracking_mode=2))
            expected = dict(stage=stage, allocation_requests=count, command_requests=0, overflow=False,
                            expected_allocation_requests=metadata_count, requests=requests)
            addresses = [r['SDK_returned_address'] for r in requests]
            need(len(addresses) == len(set(addresses)), 'simultaneously held allocations have distinct SDK objects')
            allocations[stage] = addresses
        exact(row, expected, 'independent observation ' + stage)
    # After release SDK addresses may legitimately recur. Only reject aliases
    # with objects that source ownership keeps alive at that exact point.
    need(allocations['slots-513th-reborrow'][0] not in allocations['slots-cold-513-held'][:512],
         '513th miss cannot alias one of512 active reborrows')
    a, b = allocations['bytes-cold-first'][0], allocations['bytes-cold-second'][0]
    need(a != b and allocations['bytes-second-reborrow'][0] != a, '8MiB live-owner alias')
    old, peer, short = (allocations[name][0] for name in
        ('owners-initial', 'owners-held-owner-not-idle', 'owners-different-length-miss'))
    need(old != peer and short not in (old, peer), 'live/moved or cached16B owner cannot become12B allocation')
    need(allocations['budget-first-four'][0] != allocations['budget-second-four'][0], 'two live budget owners distinct')
    return allocations


def array_specs():
    old = (0x3f800000, 0x80000000, 0x40000000, 0xc0400000)
    peer = (0x40800000, 0, 0xc0a00000, 0x40c00000)
    return [
        ('slots-cold-all', 513, None), ('slots-warm-all', 513, None),
        ('bytes-cold-first', CACHE // 4, (0x3f800000,)), ('bytes-cold-second', CACHE // 4, (0xc0000000,)),
        ('bytes-warm-first-after-second', CACHE // 4, (0x40400000,)), ('bytes-warm-second', CACHE // 4, (0xc0800000,)),
        ('owners-old-after-peer', 4, old), ('owners-peer', 4, peer),
        ('owners-hit-before-release', 4, (0x40e00000, 0xc1000000, 0x80000000, 0x41100000)),
        ('owners-old-final', 4, old), ('owners-short-final', 3, (0x41200000, 0x80000000, 0xc1300000)),
        ('owners-new-final', 4, peer), ('budget-first-after-refusal', 1, (0x3f800000,)),
        ('budget-second-after-refusal', 1, (0x40000000,)), ('budget-old-final', 1, (0x40000000,)),
        ('budget-new-final', 1, (0x40400000,))]


def expected_array(name):
    for stem, count, words in array_specs():
        if name == stem:
            if words is None:
                return b''.join(struct.pack('<f', (i + 1) / 1024 if name == 'slots-cold-all' else -(i + 1) / 2048)
                                for i in range(count))
            return struct.pack('<' + 'I' * len(words), *words) * (count if len(words) == 1 else 1)
    raise ValueError('unknown array stem')


def compare_array(raw, stem):
    exact(raw, expected_array(stem), 'every finite F32 bit including signed zero: ' + stem)


def manifest_contract(value):
    need(type(value) is dict and 'observations' in value, 'pool manifest object')
    observations(value['observations'])
    arrays = [dict(file=stem + '.f32', elements=count, raw_bytes=4 * count, raw_saved=True)
              for stem, count, _ in array_specs()]
    exact(value, dict(schema=SCHEMA, complete=True, production_source='a6aaaf1', production_build=str(RUNTIME),
        library=str(RUNTIME / 'matvec.metallib'), library_sha256=SHADER, cache_bytes=CACHE,
        ordinary_budget_bytes=BUDGET, object_limit=512,
        cases=['object-limit', 'byte-limit', 'ownership-exact-length', 'precharged-budget'],
        observations=value['observations'], arrays=arrays, original_error='',
        observation_scope='current-thread original newBufferWithLength:options: and commandBuffer; unchanged forwarding',
        all_saved_arrays_complete=True, model_loaded=False, GPU_compute_exercised=False,
        physical_memory_peak_measured=False, heap_driver_failure_acceptance=False,
        Muse_or_Session_acceptance=False, performance_acceptance=False), 'new generic pool schema')


def closed_tree(root):
    root = absolute(root); ancestry = parents(root)
    result = {}
    with os.scandir(root) as entries:
        for entry in entries:
            info = (root / entry.name).lstat()
            need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'ordinary single-link capture leaf')
            result[entry.name] = stamp(info)
    exact(set(result), {'manifest.json'} | {stem + '.f32' for stem, _, _ in array_specs()}, 'flat capture closed set')
    need(ancestry == parents(root), 'tree ancestor guard')
    return result


def review_capture(reads, capture):
    capture = absolute(capture)
    reads.closed(capture)
    manifest_contract(reads.document(capture / 'manifest.json'))
    for stem, _, _ in array_specs():
        compare_array(reads.read(capture / (stem + '.f32')), stem)
    return dict(observation_rows=70, complete_arrays=16, complete_raw_bytes=33558644,
        complete_large_arrays=4, complete_large_bytes=4 * CACHE, pool_object_bound=512, pool_byte_bound=CACHE,
        slots_reborrow_SDK_requests=[0, 1], full8MiB_reborrow_SDK_requests=[0, 1],
        budget_refusals=4, public_command_requests=0, direct_private_pool_occupancy_read=False,
        model_resource_acceptance=False, Muse_or_Session_acceptance=False, physical_memory_peak_measured=False,
        heap_driver_failure_acceptance=False, performance_acceptance=False)


def audit(root=CAPTURE):
    root = absolute(root)
    with Reads() as reads:
        results = {role: review_capture(reads, root / role) for role in ('normal', 'validation')}
    return dict(schema='workspace-pool-bounds-independent-content-v1', captures=results,
        semantic_reads=reads.identities, all_semantic_read_after_guards=True,
        source_build_provider_original_terminal_binding_verified=False, model_resource_acceptance=False,
        complete_compile_runtime_closure=False, Muse_or_Session_acceptance=False, performance_acceptance=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
