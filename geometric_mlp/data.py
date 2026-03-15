import torch
from torchvision import datasets, transforms
from torchvision.transforms.functional import rotate

def get_dataloaders(batch_size: int):
    """
    Returns training and testing dataloaders for MNIST.
    The training data is not rotated. The test data is kept as is,
    and rotations will be applied manually during the evaluation phase.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        './data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        './data', train=False, transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, test_loader

def rotate_img(img_tensor: torch.Tensor, angle: float) -> torch.Tensor:
    return rotate(img_tensor, angle)
