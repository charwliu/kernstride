#!/bin/sh
# Use an isolated registry, profile and loopback endpoint.
set -eu
[ "${KS_MODEL_LOCK_PID:-}" = "$$" ] || exec python3 "$(dirname "$0")/model_lock.py" /bin/sh "$0" "$@"
umask 077
exe=$(cd "$1" && pwd)/kernstride
model=$(cd "$2" && pwd)
work=$(mktemp -d "${TMPDIR:?}/ks-management.XXXXXX")
export KERNSTRIDE_HOME=$work CODEX_HOME=$work/codex KERNSTRIDE_HOST=127.0.0.1:${KS_TEST_PORT:-31976}
unset KERNSTRIDE_API_KEY KS_VISION_AUDIT KS_VISION_AUDIT_DIR
server=
trap 'status=$?; if [ -n "$server" ]; then kill "$server" 2>/dev/null || :; wait "$server" || :; fi; if [ "$status" != 0 ]; then tail -25 "$work/log"; fi; rm -rf "$work"' EXIT
printf 'FROM "%s"\nPARAMETER num_ctx 65536\n' "$model" >"$work/Modelfile"
"$exe" create test:v1 -f "$work/Modelfile"
"$exe" launch codex --model test:v1 --config
"$exe" show test:v1 | grep -q 'visual=.*descriptor=.*"mtp"'
"$exe" serve --speech --sessions 1 --cache-ram-mib 0 >"$work/log" 2>&1 &
server=$!
until grep -q 'KernStride http' "$work/log"; do kill -0 "$server"; sleep .2; done
python3 - "$exe" <<'PY'
import base64, concurrent.futures, http.client, json, os, pathlib, struct, subprocess, sys, time, zlib
exe = sys.argv[1]
home = pathlib.Path(os.environ['KERNSTRIDE_HOME'])
profile = home / 'codex'
config = (profile / 'kernstride.config.toml').read_text()
assert 'model_context_window' not in config and 'model_auto_compact_token_limit' not in config
entry = json.loads(next(profile.glob('kernstride-models-*.json')).read_text())['models'][0]
assert entry['input_modalities'] == ['text'] and 'context_window' not in entry

def request(path, status, body=None, headers=None):
    conn = http.client.HTTPConnection(os.environ['KERNSTRIDE_HOST'], timeout=180)
    conn.request('POST' if body else 'GET', '/v1/' + path, json.dumps(body) if body else None, headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    assert response.status == status, (response.status, data[:300])
    return json.loads(data)

def sessions():
    return json.loads(subprocess.check_output([exe, 'ps', '--json'], timeout=3))['sessions']

for args in (['rm', 'test:v1', '--dry-run'], ['clear-cache', '--dry-run'], ['ps', '--unknown'],
             ['stop', 'test:v1', 'extra'], ['load', 'test:v1', 'extra'], ['pull', 'test:v1', 'extra'],
             ['create', 'new', '-f', home / 'Modelfile', 'extra'], ['list', 'extra'], ['show', 'test:v1', 'extra']):
    bad = subprocess.run([exe, *args], capture_output=True)
    assert bad.returncode and b'argument' in bad.stderr, (args, bad)
subprocess.run([exe, 'show', 'test:v1'], check=True, capture_output=True)
# Keep the real snapshot intact and vary only fields that describe() cannot verify.
original = json.loads((home / 'model-test:v1.json').read_text())
copy = home / 'model-zeta.json'
try:
    for change in (dict(revision=" "), dict(manifest={}), dict(created=False)):
        copy.write_text(json.dumps(dict(original, id="zeta", **change)))
        for args in (["list"], ["ls"], ["show", "zeta"], ["run", "zeta", "Hi", "--backend", "metal", "--max-tokens", "1"]):
            bad = subprocess.run([exe, *args], capture_output=True)
            message = b"invalid artifact identity" if args[0] == "run" and "manifest" in change else b"invalid model registration"
            assert bad.returncode == 1 and not bad.stdout and bad.stderr.strip() == message, bad
finally:
    copy.unlink(missing_ok=True)
bad = subprocess.run([exe, 'create', 'apple-speech', '-f', home / 'Modelfile'], capture_output=True)
assert bad.returncode and b'model id in use' in bad.stderr, bad
listed = {m['id']:m for m in request('models', 200)['data']}
assert len(listed) == 2 and listed['apple-speech'] == request('models/apple-speech', 200)
assert set(listed['apple-speech']['endpoints']) == {'/v1/audio/speech', '/v1/audio/transcriptions'}
assert request('models/missing', 404)['error']['code'] == 'model_not_found'
assert request('models/test%3Av1', 200) == request('models/test:v1', 200)
request('models/test%XZ', 400)
for invalid, param in [(dict(model='', input='hi'), 'model'),
                       (dict(model='missing', input=42), 'input'),
                       (dict(model='missing', input='hi', temperature='abc'), 'temperature'),
                       (dict(model='missing', input=[dict(role='user', content=[dict(type='input_image', detail='bad')])]),
                        'input[0].content[0].detail')]:
    assert request('responses', 400, invalid)['error']['param'] == param
assert request('responses', 404, dict(model='missing', input='hi'))['error']['code'] == 'model_not_found'
assert request('chat/completions', 400, dict(model='missing', messages=False))['error']['param'] == 'messages'

# A valid, compressible grayscale raster over the worker's 16 Mi-pixel limit.
def chunk(tag, value):
    return struct.pack('>I', len(value)) + tag + value + struct.pack('>I', zlib.crc32(tag + value))

w, h = 4097, 4096
png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0)) +
       chunk(b'IDAT', zlib.compress(bytes((w+1)*h))) + chunk(b'IEND', b''))
image = dict(type='input_image', image_url='data:image/png;base64,' + base64.b64encode(png).decode())
error = request('responses', 413, dict(model='test:v1', stream=True, input=[dict(role='user', content=[image])]))
assert error['error']['param'] == 'input[0].content[0].image_url' and not sessions()

for path, fields, key in [
    ('audio/speech', dict(input='hello', voice='kernstride-unavailable-voice-999'), 'voice'),
    ('audio/speech', dict(input='hello', language='zz-XX'), 'language'),
    ('audio/transcriptions', dict(file='YWJj'), 'file'),
]:
    error = request(path, 400, dict(model='apple-speech', **fields))['error']
    assert error['param'] == key and error['message'] == key, error
subprocess.run([exe, 'stop', 'apple-speech'], check=True)
for bad in (dict(invalid=1), dict(speed=3), dict(response_format='mp3'), dict(language=''),
            dict(voice='\u3000'), dict(language='\u00a0'), dict(input='\u2003'),
            dict(reference_text='\u3000', reference_audio='YWJj'),
            dict(voice=42), dict(stream='yes'), dict(language=False), dict(reference_audio=[]),
            dict(reference_text=3), dict(speed=None), dict(voice='a\x00b')):
    error = request('audio/speech', 400, dict(model='apple-speech', input='hello') | bad)
    assert error['error']['param'] == next(iter(bad)), error
    assert not json.loads(subprocess.check_output([exe, 'ps', '--json']))['media_models']['apple-speech']['loaded']

subprocess.run([exe, 'load', 'apple-speech'], check=True, timeout=15)
speech = json.loads(subprocess.check_output([exe, 'ps', '--json']))['media_models']['apple-speech']
assert speech == dict(architecture='system', loaded=True, busy=False), speech
subprocess.run([exe, 'stop', 'apple-speech'], check=True, timeout=15)

body = dict(model='test:v1', input='Count from 1 to 500', max_output_tokens=128)
assert request('responses', 504, body, {'X-KernStride-Service-Ms':'1'})['error']['code'] == 'service_timeout'
failed, = sessions()
assert failed['failure'] and failed['model'] == 'test:v1' and failed['capacity'] == 65536
assert failed['idle_unload_seconds'] is None and not failed['denied_bytes']
assert failed['identity'] and not failed['reserved_bytes'] and not failed['device_bytes']
with concurrent.futures.ThreadPoolExecutor() as pool:
    future = pool.submit(request, 'responses', 200, body)
    deadline = time.monotonic() + 120
    while not (active := [s for s in sessions() if s['busy']]):
        assert not future.done() and time.monotonic() < deadline
        time.sleep(.05)
    assert all(s['idle_unload_seconds'] is None and not s['denied_bytes'] for s in active)
    assert 'idle_unload_seconds=busy' in subprocess.check_output([exe, 'ps'], text=True, timeout=3)
    subprocess.run([exe, 'stop', 'unrelated'], timeout=3, check=True)
    assert not future.done()
    future.result()
    ps = subprocess.check_output([exe, 'ps'], text=True)
    assert all(key in ps for key in ('test:v1', 'reserved_bytes=', 'device_bytes=', 'idle_unload_seconds='))
    assert subprocess.run([exe, 'stop', ''], capture_output=True).returncode
    subprocess.run([exe, 'load', 'test:v1'], check=True, timeout=30)
    idle, = sessions()
    assert 0 < idle['idle_unload_seconds'] <= 300 and not idle['failure']
    future = pool.submit(request, 'responses', 200, dict(body, input='Write 500 lines of Python', max_output_tokens=512))
    deadline = time.monotonic() + 20
    while not any(s['busy'] for s in sessions()):
        assert not future.done() and time.monotonic() < deadline
        time.sleep(.05)
    with subprocess.Popen([exe, 'stop', 'test:v1']) as stop:
        time.sleep(.15)
        assert sessions()[0]['busy'] and stop.poll() is None
        request('audio/speech', 504, dict(model='apple-speech', input='hello'),
                {'X-KernStride-Queue-Ms':'100', 'X-KernStride-Service-Ms':'1'})
        future.result()
        assert stop.wait(timeout=5) == 0 and not sessions()
print('management checks passed')
PY
