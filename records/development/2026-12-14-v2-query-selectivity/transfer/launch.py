"""Single-head confirmation, separate declaration after observation of the frozen square."""
from pathlib import Path
import sys,json,shlex,subprocess,re,base64,datetime
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import control as c

def package():
    payload,ledger=c.inputs('star')
    m=c.H.parent/'2026-12-13-track1d-and-relational-stars/half0_relational_star_manifest.json'
    fit=c.C/'clean-60-v2-observe-tokens.json'
    source=c.read(m)['physics_kar_stars']
    truth={v['id']:v['tokens']for v in c.read(fit)if v['half']==0 and v['correct']}
    seq={t['id']:t['tokens'] for t in source['sequences']}
    assert set(truth)=={t['donor_id']for t in source['templates']}
    donor=c.read(c.bundle.PROTOCOL/'protocol.json')['provenance']['donor']
    cases=[]; order=[]
    for t in source['templates']:
        name=t['donor_id']
        if name==donor:
            continue
        case=dict(drop=t['drop_slot'],rise=t['rise_slot'])
        for role in ('A','R'):
            a,b,d=[seq[t['sequences'][f'{cell}_{role}']] for cell in ('00','10','01')]
            assert a[:t['common_prompt_len']]==truth[name]
            assert len(a)==len(b)==len(d)
            for row,slot in ((b,'drop'),(d,'rise')):
                assert [i for i,(u,v)in enumerate(zip(a,row)) if u!=v]==[case[slot]]
            case[role]=[a,b,d]
        order.append(t['template_index'])
        cases.append(case)
    assert len(set(order))==14
    payload['star.py']=payload['probe.py']
    for k in ('probe.py','test_probe.py'):
        payload[k]=(D/k).read_bytes()
        compile(payload[k],k,'exec')
    payload['inputs.json']=json.dumps(dict(control=json.loads(payload['inputs.json']),templates=cases)).encode()
    ident=json.loads(payload['identity.json'])
    ident.update(part='transfer',stimulus=c.sha(payload['inputs.json']))
    payload['identity.json']=json.dumps(ident).encode()
    ledger['worker']={k:c.sha(v)for k,v in payload.items()}
    for p in [m,fit,D/'launch.py',D/'probe.py',D/'test_probe.py',D/'question.json',D/'parameters.json',c.H/'star/result.json']:
        ledger['sources'][str(p.relative_to(c.ROOT))]=c.sha(p.read_bytes())
    return payload,ledger,order

def main(path):
    assert re.fullmatch(r'/tmp/vq\.[a-zA-Z0-9]+',path)
    payload,bindings,order=package()
    c.save(D/'bindings.json',bindings)
    stamp=c.sha((D/'bindings.json').read_bytes())
    w,p,n=c.read(D/'question.json')
    plan=dict(format='fixed-query-transfer/1',declared_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
       why_this_direction=w,hypothesis=p,prediction=p,would_weaken_it=n,
       repeating_pattern_check='The original square conditions on two specific heights. Exclude its donor, take both anchors and require both backgrounds. Distinguish an effect on R alone from an unconditioned effect on A as well.',
       parameters=c.read(D/'parameters.json'),template_indices=order,inputs=list(bindings['sources']),
       operation='v2-query-template-transfer',events='events.jsonl',bindings_sha256=stamp)
    c.save(D/'declaration.json',plan)
    assert c.check_native_run(D,D/'declaration.json')==plan
    def cpu(cmd,blob=b''):
        return subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ForwardAgent=no','-o',
            'StrictHostKeyChecking=yes','-o','ServerAliveInterval=30','secondary-test-host',
            f'cd {path} && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=4 && nice -n 10 env/bin/python -I -B '+cmd],input=blob)
    rec=c.Recorder(D/'events.jsonl',dict(project='weight-patterns',run=c.H.name+'-transfer',operation=plan['operation'],
        phase_name='fixed_query_measurement',source_bindings_sha256=stamp,declaration_sha256=c.sha((D/'declaration.json').read_bytes())))
    ok=False
    try:
        with rec.span('research.invocation',attributes={'phase_name':'stage'}):
            blob=json.dumps({k:[base64.b64encode(v).decode(),c.sha(v)] for k,v in payload.items()}).encode()
            assert cpu('-c '+shlex.quote(c.STAGE)+' transfer',blob).strip()==b'verified'
        with rec.span('research.invocation',attributes={'phase_name':'unit'}):
            msg=cpu('-c '+shlex.quote('import sys,runpy;sys.path.insert(0,"transfer");runpy.run_path("transfer/test_probe.py")'))
            c.save(D/'test.json',dict(result=msg.decode()))
            print(msg.decode(),flush=True)
        with rec.span('research.invocation',attributes={'phase_name':'template-replay'}):
            raw=cpu('transfer/worker.py')
            d=json.loads(raw)
            assert d['run']['inputs']==json.loads(payload['identity.json'])
            with (D/'result.json').open('xb') as f:
                f.write(raw)
            print(c.sha(raw),len(raw),d['run'])
        ok=True
    finally:
        rec.close('FINISHED' if ok else 'FAILED')

if __name__=='__main__':
    main(sys.argv[1])
