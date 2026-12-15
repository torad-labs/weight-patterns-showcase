"""The validated retired input can move inodes, but changing bytes or identity revokes admission."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pipeline.research_guard import input_archives as archives
from pipeline.weight_edit import retired_admission as admission, working_identity


class RetiredAdmissionTests(unittest.TestCase):
    def test_restored_inode_then_same_size_replacement_is_refused(self):
        with TemporaryDirectory() as tmp, patch.object(admission.baseline,'ROOT',Path(tmp)):
            root=Path(tmp)
            source=root/'old-run'
            folder=source/'working';folder.mkdir(parents=True)
            seed=root/'original'; seed.write_bytes(b'original')
            model=folder/'model.gguf';model.write_bytes(b'the retired model')
            native=admission.baseline.digest(model)
            old_stamp=working_identity.fingerprint(model)
            (folder/'old-inode').hardlink_to(model)
            model.unlink();model.write_bytes(b'the retired model')
            self.assertNotEqual(working_identity.fingerprint(model),old_stamp)
            ident=dict(kind=working_identity.KIND,run='old-run',generation=9,original_sha256='a'*64)
            state=dict(format=working_identity.FORMAT,status='ready',model_file=str(model),generation=9,
                       file_identity=old_stamp,model_identity=ident,model_sha256=None,
                       original_file=str(seed),original_file_identity=working_identity.fingerprint(seed))
            state_file=folder/'state.json';state_file.write_text(json.dumps(state))
            hist=root/'records/maintenance-runs/2026-11-17-evening-retention/retired-model.sha256'
            hist.parent.mkdir(parents=True);hist.write_text(native+'  '+str(model.relative_to(root))+'\n')
            registry=root/archives.REGISTRY;registry.mkdir(parents=True)
            logfile=registry/'verifications/restored.txt'
            logfile.parent.mkdir();logfile.write_text('verified')
            path=registry/'restored.json'
            files={'.':dict(bytes=model.stat().st_size,sha256=native)}; inv=archives.inventory_sha256(files)
            record=dict(input=str(model.relative_to(root)),files=files,inventory_sha256=inv,
                        provenance={'sources':{str(p.relative_to(root)):admission.baseline.digest(p)
                                                for p in (hist,state_file)}},
                        remote_bytes_verified=dict(files=1,bytes=model.stat().st_size,inventory_sha256=inv,
                                                   output_sha256=admission.baseline.digest(logfile)))
            path.write_text(json.dumps(record));record['name']=path.name
            (registry/archives.RECEIPTS).mkdir()
            problems,stamps=archives.held(root,record);self.assertEqual(problems,[])
            archives.stamp(root,record,stamps)
            app=SimpleNamespace(held=SimpleNamespace(SOURCE=source,CGROUP=root/'cgroup',
                working_identity=working_identity,frozen=lambda _:self.fail('wrong historical inode')))
            dec={'retired_input_admission':{'archive':admission.baseline.binding(path)}}
            with patch.object(admission,'ARCHIVE',path),patch.object(archives,'one',return_value=(record,[])):
                gate=admission.bind(app,dec)
                self.assertEqual(gate({'state':state}),state)
                model.write_bytes(b'Xhe retired model')
                with self.assertRaisesRegex(ValueError,'current verified file receipt'):
                    gate({'state':state})
