import torch

print(torch.__version__)
cuda_available = torch.cuda.is_available()
print(cuda_available)
print(torch.version.cuda)

if cuda_available:
	print(torch.cuda.get_device_name(0))
else:
	print("CUDA is not available in this PyTorch build or on this machine.")