"""Read resources and test a tiny MPS operation. No model download or training."""
from pathlib import Path
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
def sysctl(key):
    result = subprocess.run(['sysctl', '-n', key], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else 'unavailable: ' + result.stderr.strip()
chip = sysctl('machdep.cpu.brand_string')
memory = sysctl('hw.memsize')
report = dict(python=sys.executable, platform=platform.platform(), chip=chip,
              physical_memory_gib=int(memory)/2**30 if memory.isdigit() else memory,
              disk_free_gib=round(shutil.disk_usage(ROOT).free/2**30,1),
              versions={p:version(p) for p in ['torch','transformers','huggingface-hub','safetensors','numpy','scikit-learn']},
              mps_built=torch.backends.mps.is_built(), mps_available=torch.backends.mps.is_available())
if report['mps_available']:
    try:
        with torch.inference_mode():
            x = torch.ones((32,64), device='mps', dtype=torch.float16)
            y = x @ x.T
            torch.mps.synchronize()
            assert torch.isfinite(y).all().item()
            assert torch.allclose(y.cpu().float(), torch.full((32,32),64.))
        report['mps_fp16_matmul'] = 'passed'
    except Exception as error:
        report['mps_fp16_matmul'] = f'failed: {type(error).__name__}: {error}'
else:
    report['mps_fp16_matmul'] = 'not run: MPS unavailable'
print(json.dumps(report, indent=2))
(OUT / 'hardware_environment.json').write_text(json.dumps(report,indent=2)+'\n')
print('\nNo model downloaded. No experiment run.')
print('Saved:', OUT / 'hardware_environment.json')
