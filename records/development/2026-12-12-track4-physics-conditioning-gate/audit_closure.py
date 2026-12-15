"""Use exactly the same independent readout as for the first crossing."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import H,II,G,study,torch,audit
if __name__=='__main__':
    deps=[Path(__file__),H/'audit.py',H/'terminal.py',H/'closure.json',H/'closure.npz',
          H/'natural.json',H/'panel.json',H/'stock.npz',II/'graph.py',G]
    with study('audit-closure',deps),torch.inference_mode():audit('closure.npz','closure.json','closure-results.json')
