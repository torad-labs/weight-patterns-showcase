"""Compile this standalone file on the configured build host. Save the actual compiler transcript."""
from pathlib import Path
import hashlib
import subprocess
import sys
import re

base = Path(__file__).resolve().parent
src = (base / 'ConditionalAction.lean').read_bytes()
names = re.findall(r'^theorem (\w+)', src.decode(), re.M)
digest = hashlib.sha256(src).hexdigest()
probe = ''.join(f'\n#print axioms ConditionalAction.{t}' for t in names)
compiler = sys.argv[1]+'/compiler/bin/lean'
assert re.fullmatch('/tmp/action-[a-zA-Z0-9]+/compiler/bin/lean',compiler)
job = subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ForwardAgent=no',
                      '-o','StrictHostKeyChecking=yes','buildbox',
                      f'{compiler} --version && {compiler} -j1 --stdin'],
                     input=src+probe.encode()+b'\n',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
transcript = job.stdout.decode()
ok = []
for t in names:
    line = re.search(r"^'ConditionalAction\."+t+r"' (.*)$",transcript,re.M)
    if not line:
        continue
    claim = line.group(1)
    m = re.fullmatch(r'depends on axioms: \[(.*)\]',claim)
    if claim=='does not depend on any axioms' or (m and set(m.group(1).split(', ')) <= {'propext','Classical.choice','Quot.sound'}):
        ok.append(t)
valid = job.returncode==0 and names==ok and names and 'version 4.36.0' in transcript and 'sorry' not in transcript
target = 'proof.txt' if valid else 'failed-'+digest[:12]+'.txt'
with (base/target).open('x') as f:
    f.write(f'source sha256 {digest}\ncompiler exit {job.returncode}\n')
    f.write(transcript)
print(target,digest,len(ok),'of',len(names))
if not valid:
    print(transcript[:2400])
    raise SystemExit(1)
