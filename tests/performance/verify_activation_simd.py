"""Independent rational Q8 oracle, bounded fixtures and guarded capture reader.

No native arithmetic, C++ executable, GPU, numpy or host float operation is an
oracle. Each F32/F16 primitive rounds an exact rational to nearest, ties even.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

KINDS = {'q8_0': (32, 34), 'q8_k': (256, 292)}
GUARD = b'\xa5' * 64


class ReviewError(ValueError):
    """Invalid fixture/capture or unprovable evidence."""


def require(value, message):
    if not value:
        raise ReviewError(message)


def uint(value, bits=32):
    require(type(value) is int and 0 <= value < 1 << bits, f'uint{bits} required')
    return value


def round_even(value):
    """Round a signed exact rational to an integer; no host float conversion."""
    value = Fraction(value)
    if value < 0:
        return -round_even(-value)
    q, r = divmod(value.numerator, value.denominator)
    return q + int(2*r > value.denominator or
                   (2*r == value.denominator and q % 2 == 1))


def power2(exponent):
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def binary_round(value, exponent_bits, fraction_bits, negative_zero=False):
    """Encode finite exact value; overflow yields signed infinity.

    Subnormals are rounded on their fixed lattice. Normal binade selection uses
    rational comparisons, rather than the production significand/shift algorithm.
    """
    value = Fraction(value)
    negative = value < 0 or (value == 0 and negative_zero)
    sign = int(negative) << (exponent_bits + fraction_bits)
    value = abs(value)
    if not value:
        return sign
    bias = (1 << (exponent_bits-1))-1
    emin, emax = 1-bias, bias
    exponent = value.numerator.bit_length()-value.denominator.bit_length()
    if value < power2(exponent):
        exponent -= 1
    if exponent < emin:
        code = round_even(value/power2(emin-fraction_bits))
        return sign | code  # rounding can promote to minimum normal
    if exponent > emax:
        return sign | (((1 << exponent_bits)-1) << fraction_bits)
    significand = round_even(value/power2(exponent-fraction_bits))
    if significand == 1 << (fraction_bits+1):
        significand >>= 1
        exponent += 1
    if exponent > emax:
        return sign | (((1 << exponent_bits)-1) << fraction_bits)
    return sign | ((exponent+bias) << fraction_bits) | (significand-(1 << fraction_bits))


@lru_cache(maxsize=65536)
def f32_value(bits):
    uint(bits)
    magnitude = bits & 0x7fffffff
    exponent, fraction = magnitude >> 23, magnitude & 0x7fffff
    require(exponent != 255, 'nonfinite F32 has no rational value')
    value = (Fraction(fraction)*power2(-149) if exponent == 0 else
             Fraction((1 << 23)+fraction)*power2(exponent-150))
    return -value if bits >> 31 else value


def finite(bits):
    return (bits & 0x7f800000) != 0x7f800000


@lru_cache(maxsize=65536)
def f32_divide(a, b):
    require(finite(a) and finite(b) and b & 0x7fffffff, 'finite divide/nonzero denominator')
    return binary_round(f32_value(a)/f32_value(b), 8, 23, bool((a ^ b) >> 31))


@lru_cache(maxsize=65536)
def f32_multiply(a, b):
    require(finite(a) and finite(b), 'finite multiply inputs')
    return binary_round(f32_value(a)*f32_value(b), 8, 23, bool((a ^ b) >> 31))


@lru_cache(maxsize=65536)
def f32_half(a):
    require(finite(a), 'finite half input')
    return binary_round(f32_value(a), 5, 10, bool(a >> 31))


def quantize_block(words, kind):
    require(kind in KINDS, 'quantization kind')
    width, size = KINDS[kind]
    require(len(words) == width, 'complete block required')
    for bits in words:
        uint(bits)
    zero = bytes(size)
    if any(not finite(bits) for bits in words):
        return zero, 2
    # Stable leftmost maximum is defined independently by an index-key ordering.
    index = max(range(width), key=lambda i: (abs(f32_value(words[i])), -i))
    selected = words[index]
    if not selected & 0x7fffffff:
        return zero, 0
    if kind == 'q8_0':
        scale = f32_divide(selected & 0x7fffffff, 0x42fe0000)
        inverse = f32_divide(0x3f800000, scale) if scale else 0
        half = f32_half(scale)
        if not finite(inverse) or half & 0x7c00 == 0x7c00:
            return zero, 2
        prefix = struct.pack('<H', half)
    else:
        inverse = f32_divide(0xc2fe0000, selected)
        if not finite(inverse):
            return zero, 2
        scale = f32_divide(0x3f800000, inverse)
        prefix = struct.pack('<I', scale)
    codes = []
    for bits in words:
        product = f32_multiply(bits, inverse)
        if not finite(product) or abs(f32_value(product)) > 128:
            return zero, 2
        code = round_even(f32_value(product))
        if not -128 <= code <= 127:
            return zero, 2
        codes.append(code)
    packed = prefix + struct.pack('<' + str(width) + 'b', *codes)
    if kind == 'q8_k':
        sums = [sum(codes[i:i+16]) for i in range(0, 256, 16)]
        packed += struct.pack('<16h', *sums)
    require(len(packed) == size, 'oracle output size')
    return packed, 0


def quantize(words, kind, initial_status=0):
    uint(initial_status)
    require(kind in KINDS, 'quantization kind')
    width, size = KINDS[kind]
    require(len(words) > 0 and len(words) % width == 0, 'nonempty whole blocks')
    output, status = bytearray(), initial_status
    for begin in range(0, len(words), width):
        block, flags = quantize_block(words[begin:begin+width], kind)
        output.extend(block)
        status |= flags
    return bytes(output), status


def fixture_cases():
    """Deterministic <=10MB suite, two initial masks; no random/GPU dependency."""
    for kind, (width, _) in KINDS.items():
        patterns = [('zero', [0]*width),
                    ('signedzero', [0x80000000 if i % 2 else 0 for i in range(width)]),
                    ('allnegativezero', [0x80000000]*width)]
        # Includes each exponent field 1..255; exponent255 includes both NaN
        # signs/payload classes and infinity in separate invalid patterns below.
        exponent_blocks = []
        for exponent in range(1,256):
            exponent_blocks.extend([(exponent << 23) | (0x80000000 if i % 2 else 0) |
                                    (0,1,0x3fffff,0x7fffff)[i % 4] for i in range(width)])
        patterns.append(('exponents-1-255', exponent_blocks))
        patterns.append(('subnormal-edges', [
            (0,1,2,63,64,65,0x3fffff,0x7fffff,0x800000,0x800001)[i % 10] |
            (0x80000000 if i % 3 == 0 else 0) for i in range(width)]))
        # Force exact inverse +/-1: every half-integer code tie is observable.
        for selected in (127,-127):
            half_codes = [binary_round(Fraction(i*2-127,2),8,23) for i in range(128)]
            block = [half_codes[i % 128] for i in range(width)]
            block[0] = binary_round(selected,8,23)
            patterns.append((f'code-half-ties-{selected}', block))
        positions = [0,1,15,16,30,31] if width == 32 else [0,1,15,16,30,31,32,63,64,127,128,255]
        for left,right in zip(positions,positions[1:]):
            for sign in (0,0x80000000):
                block = [0x3f800000]*width
                block[left],block[right] = 0x42fe0000 | sign, 0x42fe0000 | (sign ^ 0x80000000)
                patterns.append((f'firstmax-{left}-{right}-{sign>>31}',block))
        # Half-scale rounding boundaries, overflow midpoint, normal/subnormal
        # transition and zero midpoint; test adjacent F32 input magnitudes.
        half_bounds = [power2(-25), power2(-24), power2(-14)-power2(-25),
                       Fraction(1)+power2(-11), Fraction(65504), Fraction(65520)]
        for j, boundary in enumerate(half_bounds):
            center = binary_round(boundary*127,8,23)
            blocks = []
            for word in (center-1,center,center+1):
                blocks += [word]*width
            patterns.append((f'half-bound-{j}',blocks))
        for bad in (0x7f800000,0xff800000,0x7f800001,0xff800001,0x7fc00001,0xffc12345):
            for block_index,lane in ((0,0),(0,width-1),(2,0),(2,width-1)):
                blocks = [0x3f800000]*(3*width)
                blocks[block_index*width+lane] = bad
                patterns.append((f'invalid-{bad:08x}-{block_index}-{lane}',blocks))
        # Explicit reciprocal overflow vs scale-underflow-to-zero boundaries.
        for word in (1,2,63,64,65,0x007fffff,0x00800000,0x7f7fffff):
            patterns.append((f'extreme-{word:08x}',[word]*width))
        for count in (1,2,3,63,64,65,128):
            words = [binary_round(Fraction((i*37)%251-125,8),8,23)
                     for i in range(count*width)]
            patterns.append((f'grid-{count}',words))
        for name, words in patterns:
            for mask in (0,0x100):
                yield {'name':f'{kind}-{name}-status{mask:x}', 'kind':kind,
                       'blocks':len(words)//width,'input_file':f'{kind}-{name}-status{mask:x}.u32',
                       'initial_status':mask}, words


def write_fixtures(root):
    root = Path(root)
    root.mkdir(parents=False, exist_ok=False)
    cases = []
    for case,words in fixture_cases():
        raw = struct.pack('<'+str(len(words))+'I',*words)
        with (root/case['input_file']).open('xb') as file:
            file.write(raw)
        cases.append(case)
    manifest = root/'manifest.json'
    with manifest.open('x') as file:
        json.dump({'schema':'activation-simd-fixtures-v1','cases':cases},file,indent=2)
        file.write('\n')
    return manifest


def stamp(s):
    return (s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def read_owned(path, identities, size=None, limit=16 << 20):
    path = Path(path).absolute()
    require(not path.is_symlink(),'symlink evidence refused')
    target = path.resolve(strict=True); before = target.lstat()
    require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size <= limit,
            'bounded ordinary single-link evidence required')
    primary = None; file = target.open('rb')
    try:
        require(stamp(before)==stamp(os.fstat(file.fileno())),'open guard')
        raw = file.read(limit+1)
        require(stamp(before)==stamp(os.fstat(file.fileno()))==stamp(target.lstat()) and
                not path.is_symlink() and path.resolve(strict=True)==target,'read-after FD/path guard')
        require(len(raw)==before.st_size and (size is None or len(raw)==size),'evidence byte length')
        identity = {'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            file.close()
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note('Secondary evidence close: '+repr(error))
    identities[str(path)] = identity
    return raw


def no_duplicates(pairs):
    out = {}
    for key,value in pairs:
        require(key not in out,'duplicate JSON key')
        out[key] = value
    return out


def load(path, identities):
    return json.loads(read_owned(path,identities),object_pairs_hook=no_duplicates,
                      parse_constant=lambda x: (_ for _ in ()).throw(ReviewError(x)))


def safe_leaf(name):
    require(type(name) is str and name not in ('','.','..') and Path(name).name==name and
            '/' not in name and '\\' not in name,'single safe path component')
    return name


def terminal_contract(terminal, blocks):
    uint(blocks)
    require(blocks > 0, 'positive blocks')
    require(terminal['schema']=='activation-simd-terminal-v1', 'terminal schema')
    commands=terminal['commands']
    require(type(commands) is list and len(commands)==2, 'two original SDK commands required')
    for phase,row in zip(('scalar','simd'),commands):
        require(row['mode']==phase, 'original scalar/SIMD order')
        require(type(row['status']) is int and row['status']==4 and row['error'] is None,
                'original SDK terminal failed: '+phase)
        require(row['retained'] is True, 'original command must retain resources')
        for key in ('commit_calls','wait_calls'):
            require(uint(row[key])==1, 'exact original lifecycle count')
        per_group=64 if phase=='scalar' else 2
        expected_groups=[(blocks+per_group-1)//per_group,1,1]
        for key,expected in (('groups',expected_groups),('threads',[64,1,1])):
            value=row[key]
            require(type(value) is list and len(value)==3 and
                    [uint(v,64) for v in value]==expected, 'actual dispatch geometry: '+phase)
        expected_name=('engine_activation_q8_ieee_msl400_v1' if phase=='scalar' else
                       'engine_activation_q8_simd32_ieee_msl400_v1')
        require(row['function_name']==expected_name,'actual PSO function: '+phase)
    return True


def review_capture(fixtures, capture):
    identities = {};fixtures=Path(fixtures);capture=Path(capture)
    manifest = fixtures if fixtures.is_file() else fixtures/'manifest.json'
    suite = load(manifest,identities);fixture_root=manifest.parent
    require(suite['schema']=='activation-simd-fixtures-v1','fixture schema')
    cases=suite['cases'];require(type(cases) is list and len(cases)>0,'nonempty cases')
    require(len(cases)<=1024, 'bounded fixture case count')
    require(not capture.is_symlink(), 'capture symlink')
    capture_manifest=load(capture/'manifest.json',identities)
    require(capture_manifest['schema']=='activation-simd-capture-v1' and
            capture_manifest['complete'] is True and
            type(capture_manifest['cases']) is int and capture_manifest['cases']==len(cases) and
            capture_manifest['performance_acceptance'] is False, 'complete capture manifest')
    require({p.name for p in capture.iterdir()}=={'manifest.json'} | {safe_leaf(c['name']) for c in cases},
            'capture closed tree')
    names=set();results=[]
    for case in cases:
        name=safe_leaf(case['name']);require(name not in names,'duplicate case');names.add(name)
        kind=case['kind'];require(kind in KINDS,'kind');width,stride=KINDS[kind]
        blocks=uint(case['blocks']);require(0<blocks<=4096,'bounded block count')
        initial=uint(case['initial_status']);leaf=safe_leaf(case['input_file'])
        raw=read_owned(fixture_root/leaf,identities,size=blocks*width*4)
        words=struct.unpack('<'+str(blocks*width)+'I',raw)
        wanted,status=quantize(words,kind,initial)
        root=capture/name;require(not root.is_symlink(),'case symlink')
        expected={'input-final.bin','scalar-output.bin','simd-output.bin',
                  'scalar-status.bin','simd-status.bin','terminal.json'}
        require({p.name for p in root.iterdir()}==expected,'case closed tree')
        terminal=load(root/'terminal.json',identities)
        terminal_contract(terminal,blocks)
        require(read_owned(root/'input-final.bin',identities,size=len(raw)+128)==GUARD+raw+GUARD,
                'complete guarded input changed')
        for phase in ('scalar','simd'):
            actual=read_owned(root/f'{phase}-output.bin',identities,size=len(wanted)+128)
            require(actual==GUARD+wanted+GUARD,'complete output/guard/oracle mismatch: '+name+'/'+phase)
            flags=read_owned(root/f'{phase}-status.bin',identities,size=132)
            require(flags==GUARD+struct.pack('<I',status)+GUARD,'status initial mask/rejection/guard mismatch')
        results.append({'name':name,'kind':kind,'blocks':blocks,'bytes':len(wanted),
                        'expected_status':status,'full_output_and_guards_pass':True})
    return {'schema':'activation-simd-independent-v1','oracle':'unbounded-integer-exact-rational-RNE-per-primitive',
            'mathematics_pass':True,'cases':results,'source_identities':identities,
            'parent_input_and_native_binding_verified':False,'performance_acceptance':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--fixtures',type=Path,metavar='NEW_ROOT')
    group.add_argument('--review',type=Path,metavar='CAPTURE')
    parser.add_argument('--fixture-root',type=Path)
    args=parser.parse_args()
    if args.fixtures:
        print(write_fixtures(args.fixtures))
    else:
        require(args.fixture_root is not None,'--fixture-root required')
        print(json.dumps(review_capture(args.fixture_root,args.review),sort_keys=True,indent=2))


if __name__=='__main__':
    main()
