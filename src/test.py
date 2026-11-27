import torch

print("PyTorch:", torch.__version__)
print("HIP:", torch.version.hip)
print("GPU доступна:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.randn(
        4096, 4096,
        device="cuda"
    )

    y = x @ x

    torch.cuda.synchronize()

    print("Вычисления выполнены!")
    print("Результат:", y.mean().item())