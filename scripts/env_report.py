# Print the exact library / GPU versions of the current environment (paste into env/versions_used.txt).
import importlib, platform, sys
print('python', sys.version.split()[0], '|', platform.platform())
for m in ['torch', 'torchvision', 'transformers', 'accelerate', 'peft', 'bitsandbytes', 'numpy', 'pandas', 'scipy', 'sklearn',
          'PIL', 'lingua', 'sentence_transformers', 'easyocr', 'pyserini']:
    try: print(m, getattr(importlib.import_module(m), '__version__', '?'))
    except Exception: print(m, 'not installed')
try:
    import torch
    print('cuda', torch.version.cuda, '| cudnn', torch.backends.cudnn.version(), '|',
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
except Exception as e: print('torch/cuda unavailable', e)
