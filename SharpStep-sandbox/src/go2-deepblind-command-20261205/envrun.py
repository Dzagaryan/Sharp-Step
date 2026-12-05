from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "go2-deblur-multimodal-20261204"
sys.path.insert(0,str(OLD))
