"""Host-only point-to-point transport. No shell environment, repo or bucket URLs on the worker."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL = HERE.parent / '2026-12-13-four-mate-receiver-control'
ARCHIVE = ROOT / 'records/maintenance-runs/2026-12-12-r2-weights-and-disk-cleanup'
RUNS = ROOT / 'studies/04-round-2-overlap/runs'
remote_runner = Path.home() / '.local/bin/remote_runner'
OWNER = 'measure-9178'
WORK = 'observe-91787646'


def load(p):
    return json.loads(p.read_bytes())


def record(name, data):
    with (HERE / name).open('x', encoding='utf-8') as out:
        json.dump(data, out, indent=1, allow_nan=False)
        out.write('\n')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def assets():
    assert sha(PROTOCOL/'protocol.json') == '9178764664c2193ea22dc251e8ced5a84d481948a8bf3cb72864729ad8354465'
    p = load(PROTOCOL/'protocol.json')
    assert sha(PROTOCOL/'inputs.json') == p['provenance']['input_only']['sha256']
    assert sha(PROTOCOL/'PairedControl.lean') == p['proof_source_sha256']
    sources = dict(p['sources_sha256'])
    for path, expected in sources.items():
        assert sha(ROOT/path) == expected, path
    originals = HERE.parent/'2026-12-12-track6-dna-transfer-and-climb-polarity/remote/staging.json'
    orig = load(originals)['objects']['stock']
    result = {}
    for row in p['checkpoint_binding']:
        if row['arm'] == 'stock':
            key, size, digest = orig['key'], orig['size'], orig['sha256']
            path = 'models/' + key.removeprefix('checkpoints/')
            manifest = originals
            name, step = 'stock', None
        else:
            seal = RUNS/row['run']/'result.json'
            sources[str(seal.relative_to(ROOT))] = sha(seal)
            data = load(seal)
            step = data[row['pass_from']]
            s, = [v for v in data['steps'] if v['pass_idx'] == step]
            digest = s['model_sha256']
            group = row['arm'][0]
            name = group + str(step)
            assert step == row.get('pass_idx', step)
            label = 'best' if row['pass_from'] == 'best_step' else 'current'
            path = str((seal.parent/'working'/(label+'.gguf')).relative_to(ROOT))
            manifest, = ARCHIVE.glob('track1'+group.lower()+'-v*-r2-manifest.json')
            obj, = [v for v in load(manifest)['files'] if v['path'] == path]
            key, size = obj['r2_key'], obj['bytes']
            assert digest == obj['sha256'] and key == 'traces/' + path.removeprefix('studies/')
        assert digest == row.get('sha256',digest) and name not in result
        sources[str(manifest.relative_to(ROOT))] = sha(manifest)
        result[name] = dict(arm=row['arm'], pass_idx=step, origin=path, key=key,
                            sha256=digest, bytes=size)
    return dict(models=result, sources=sources)


def ssh():
    rid = load(HERE/'rental.json')['instanceId']
    live = json.loads(sp.check_output([remote_runner,'cloudrift','status','--box',rid,'--json']))
    box, = [v['box'] for v in live['boxes'] if v['box']['instanceId'] == rid]
    assert box['owner'] == OWNER and box['market'] == 'cloudrift'
    known = Path.home()/'.local/share/remote_runner/local/rented-box/boxes/cloudrift'/rid/'known_hosts'
    assert known.is_file()
    return ['ssh','-T','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ForwardAgent=no',
            '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(known),
            '-o','ServerAliveInterval=30','-i',str(Path.home()/'.ssh/id_ed25519'),
            '-p',str(box['sshPort']),box['sshUser']+'@'+box['sshHost']]


def remote(conn, command):
    return [*conn, 'cd '+WORK+' && '+command]


def fetch(conn, name):
    # Individual known outputs only. Never import code from a returned directory.
    assert Path(name).name == name
    directory = HERE/'data'
    directory.mkdir(exist_ok=True)
    dst = directory/name
    arg = shlex.quote(name)
    expected = sp.check_output(remote(conn, 'sha256sum -- '+arg), text=True).split()[0]
    with dst.open('xb') as out:
        sp.run(remote(conn, 'cat -- '+arg), stdout=out, check=True)
    assert sha(dst) == expected, name
    return dict(bytes=dst.stat().st_size, sha256=expected)


def bucket():
    def key(name):
        return sp.check_output(['secret-tool','lookup','service','torad-research-r2','key',name], text=True).strip()
    values = dict(TYPE='s3',PROVIDER='Cloudflare',NO_CHECK_BUCKET='true',
                  ACCESS_KEY_ID=key('access-key-id'),SECRET_ACCESS_KEY=key('secret-access-key'),
                  ENDPOINT='https://'+key('account-id')+'.r2.cloudflarestorage.com')
    return {**os.environ, **{'RCLONE_CONFIG_TORADRESEARCH_'+k:v for k,v in values.items()}}


def transfer():
    binding = assets()
    assert binding == load(HERE/'seals.json')
    conn = ssh()
    env = bucket()
    for name, spec in binding['models'].items():
        target = name+'.gguf'
        receipt = HERE/('staged-'+name+'.json')
        if receipt.exists():
            assert load(receipt)['sha256'] == spec['sha256']
            continue
        start = time.monotonic()
        # A unique empty, private directory. The remote pack is made read-only
        # and hashed on that host; the local machine only pipes network bytes.
        cmd = ('cd packs && umask 077 && set -C && cat > '+target+
               ' && chmod 400 '+target+' && stat -c %s '+target+' && sha256sum '+target)
        with sp.Popen(['rclone','cat','toradresearch:torad-research/'+spec['key']],
                      stdout=sp.PIPE, env=env) as stream:
            try:
                output = sp.check_output(remote(conn,cmd), stdin=stream.stdout, text=True)
            finally:
                stream.stdout.close()
            assert stream.wait() == 0, name
        n,d,filename = output.split()
        assert filename == target and int(n) == spec['bytes'] and d == spec['sha256'], name
        record(receipt.name, dict(sha256=d, bytes=int(n), seconds=time.monotonic()-start,
                                  instance_id=load(HERE/'rental.json')['instanceId']))
        print('Received and verified',name,d,flush=True)


if __name__ == '__main__':
    match sys.argv[1:]:
        case ['seals']:
            obj = assets()
            record('seals.json',obj)
            print(list(obj['models']), sum(v['bytes'] for v in obj['models'].values()))
        case ['init']:
            sp.run(ssh()+['umask 077 && mkdir '+WORK+' && cd '+WORK+
                           ' && mkdir packs src && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && df -h . && free -h && nproc && python3 --version && (command -v uv || command -v pip || true)'], check=True)
        case ['shell', command]:
            sp.run(remote(ssh(),command),check=True)
        case ['stage']:
            transfer()
        case _:
            raise ValueError('seals | init | shell <command> | stage')
