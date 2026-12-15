"""Check a frozen Metal source tree and exercise its rejection paths."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import bound, sha


def inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f'Expected frozen source directory: {root}')
    files = set()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError(f'Frozen source symlink rejected: {path}')
        if path.is_file():
            files.add(str(path.relative_to(root)))
    return files


def verify(source, parent, overlays, expected):
    source, parent = Path(source), Path(parent)
    original, actual = inventory(parent), inventory(source)
    if set(overlays) != expected or actual != original | expected:
        raise ValueError('Frozen source or overlay inventory differs')
    for name in actual:
        if name in overlays:
            bound(source / name, overlays[name])
        elif sha(source / name) != sha(parent / name):
            raise ValueError('Inherited source differs: ' + name)
    return {'files': len(actual), 'overlays': len(overlays), 'all_inherited_sources_equal': True}


def check_mutations(check, original, parent, overlays, component):
    positive = check(original, parent, overlays)
    shader = f'src/metal/{component}.metal'
    # Pick an inherited model file from the capture, independent of the model family.
    model = next((p for p in sorted((parent / 'src/model').glob('*.cpp'))
                  if str(p.relative_to(parent)) not in overlays), None)
    if model is None:
        raise ValueError('Capture lacks an inherited model source for the mutation test')
    changes = {
        'inherited-model': model.relative_to(parent),
        'inherited-qwen-documentation': 'src/tokenizer/qwen_unicode.hpp',
        'overlay-content': shader,
    }
    missing = {'missing': shader}
    if component == 'head_norm':
        missing['missing-cache'] = 'include/engine/metal_gdn_cache.hpp'
        changes['cache-content'] = 'tests/metal/gdn_cache.cpp'
    cases = [*changes, *missing, 'extra', 'omitted-overlay', 'wrong-cas']
    for name in cases:
        with tempfile.TemporaryDirectory(prefix=f'{component}-source-') as directory:
            source = shutil.copytree(original, Path(directory) / 'source')
            mutated = copy.deepcopy(overlays)
            if name in changes:
                path = source / changes[name]
                path.write_bytes(path.read_bytes() + b'\n// changed\n')
            elif name in missing:
                (source / missing[name]).unlink()
            elif name == 'extra':
                (source / 'src/unlisted.cpp').write_text('// unlisted source\n')
            elif name == 'omitted-overlay':
                del mutated[f'tests/metal/{component}.cpp']
            else:
                mutated[shader]['sha256'] = '0' * 64
            try:
                check(source, parent, mutated)
            except (ValueError, FileNotFoundError):
                continue
            raise ValueError(f'{component} source mutation was accepted: {name}')
    key = 'all_nine_negative_rejected' if component == 'head_norm' else 'all_seven_negative_rejected'
    return {'cases': 1 + len(cases), 'positive': positive, key: True}


def main(check, component, parent_source='release/source'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--profile', choices=('release', 'asan', 'experimental'), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    record = json.loads((root / 'execution-before.json').read_text())
    result = check_mutations(check, root / args.profile / 'source', Path(record['parent']) / parent_source,
                             record['source_overlays'], component)
    print(json.dumps(result, indent=2))
