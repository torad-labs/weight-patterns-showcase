"""External audit of the separately bound follow-up, not an inference source."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import H,II,G,audit,study,torch
if __name__=='__main__':
    with study('exchange-read',[Path(__file__),H/'audit.py',H/'terminal.py',II/'graph.py',G,
            H/'exchange.json',H/'exchange.npz',H/'natural.json',H/'stock.npz',H/'panel.json']),torch.inference_mode():
        audit('exchange.npz','exchange.json','routing.json')
