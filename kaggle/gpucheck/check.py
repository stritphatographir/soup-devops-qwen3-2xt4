import subprocess
print(subprocess.run("nvidia-smi -L; python -c 'import torch;print(torch.__version__, torch.cuda.is_available())'; curl -sI https://pypi.org | head -1", shell=True, capture_output=True, text=True).stdout)
