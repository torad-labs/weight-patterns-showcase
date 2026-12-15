"""Local controller only. No bucket credentials, home paths or agent process on the guest."""
import json,sys,subprocess,hashlib,os,shlex
from pathlib import Path
H=Path(__file__).resolve().parent
KIT=json.loads((H/'kit.json').read_text())
JOB='cpu-'+KIT['sha256'][:16]

def remote():
    rid=json.loads((H/'rental.json').read_text())['instanceId']
    status=json.loads(subprocess.check_output(['remote_runner','cloudrift','status','--box',rid,'--json']))
    box,=[x['box'] for x in status['boxes'] if x['box']['instanceId']==rid]
    assert box['owner']=='cpu-replay' and box['market']=='cloudrift'
    # Both paths are supplied by the operator; no machine conventions ship here.
    hosts=Path(os.environ['REPLAY_HOST_KEYS'])
    identity=Path(os.environ['REPLAY_IDENTITY'])
    if not hosts.is_file() or not identity.is_file():
        raise FileNotFoundError("Operator inputs required")
    return ['ssh','-T','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ForwardAgent=no','-o','StrictHostKeyChecking=yes',
        '-o','UserKnownHostsFile='+str(hosts),'-o','ServerAliveInterval=30','-i',str(identity),
        '-p',str(box['sshPort']),box['sshUser']+'@'+box['sshHost']]

def fetch(ssh,name):
    target=H/'remote'/name
    assert not target.exists()
    expected=subprocess.check_output(ssh+[f'cd {JOB} && sha256sum {name}'],text=True).split()[0]
    payload=subprocess.check_output(ssh+[f'cd {JOB} && cat {name}'])
    assert hashlib.sha256(payload).hexdigest()==expected
    json.loads(payload)
    target.parent.mkdir(exist_ok=True)
    with target.open('xb') as out:out.write(payload)
    print('received',name,len(payload),expected,flush=True)

def execute(phase):
    sys.path.insert(0,str(H))
    from study6 import ROOT,stage,sha
    assert phase in ('verify','natural','audit','0','63','1','62','8','32')
    inputs=[H/k for k in ('relay.py','offhost.json','kit.json','make_kit.py','cpu_worker.py','rental.json','contexts.md','natural-plan.md','continuation-plan.md')]
    if phase!='verify':inputs.append(H/'remote/remote-receipt.json')
    if phase=='audit':inputs.append(H/'remote/natural-internal.json')
    for k,v in KIT['sources'].items():
        if Path(k).suffix=='.py':
            assert sha(ROOT/k)==v,k
            inputs.append(ROOT/k)
    with stage('remote-'+phase,inputs) as rec:
        ssh=remote()
        command=(f'cd {JOB} && sha256sum --check --quiet contents.sha256 && '
          'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" && '
          f'nice -n 10 ../cpu-env/bin/python -I -B cpu_worker.py {phase}')
        with rec.span('research.invocation',attributes={'phase_name':'isolated-cpu-'+phase}):
            subprocess.run(ssh+[command],check=True)
        name={'verify':'remote-receipt','natural':'natural-internal','audit':'natural-audit'}.get(phase,'continuation-'+phase)
        fetch(ssh,name+'.json')

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='exec':execute(sys.argv[2])
    elif mode=='shell':
        subprocess.run(remote()+[sys.argv[2].replace('@JOB@',JOB)],check=True)
    elif mode=='files':
        args=[f'cd {JOB} && ']
        for name in ('natural-best.npz','natural-current.npz'):
            args.append(f'stat -c "%s %n" {name} && sha256sum {name} && ')
        print(subprocess.check_output(remote()+[''.join(args)+'true'],text=True),end='')
