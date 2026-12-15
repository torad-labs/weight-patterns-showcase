"""A committed miniature experiment, used by native-writer integration tests."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
from contextlib import contextmanager


@contextmanager
def declared_run(root):
    root=Path(root)
    subprocess.run(['git','init','-q',str(root)],check=True)
    subprocess.run(['git','-C',str(root),'config','user.name','Research test'],check=True)
    subprocess.run(['git','-C',str(root),'config','user.email','test@example.invalid'],check=True)
    declaration=root/'run-declaration.json'
    declaration.write_text(json.dumps(dict(owner='A2',construction_parameters={},run_directory=str(root),model_directory=str(root),
        hypothesis='The native writer stores the declared patch exactly.',
        what_went_wrong_before='A floating-point reconstruction can differ from the recorded native codes.',
        rule='Apply the declared codes once to a separate fixture checkpoint.',
        prediction={'stored_code_mismatches':[0,0]},
        would_weaken_it='Any stored code differs from the declared code or any undeclared row changes.')))
    subprocess.run(['git','-C',str(root),'add','run-declaration.json'],check=True)
    subprocess.run(['git','-C',str(root),'commit','-qm','Declare the native writer experiment'],check=True)
    # Tests supply their own isolated ownership roots; production has no CLI override.
    with patch('pipeline.paths.SIGNAL_TRACE_RUN', root.parent), patch('pipeline.paths.ROUND_TWO_MODELS', root.parent):
        yield declaration
