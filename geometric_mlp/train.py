import torch
import torch.optim as optim
import torch.nn.functional as F
import yaml
import os
import numpy as np

from .data import get_dataloaders, rotate_img
from .model import GeometricMLP

def train(config):
    train_cfg = config['training']
    device = torch.device(train_cfg['device'] if torch.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataloaders
    train_loader, test_loader = get_dataloaders(train_cfg['batch_size'])
    train_rotation = train_cfg.get('train_rotation', 0.0)
    train_loader, test_loader = get_dataloaders(train_cfg['batch_size'])

    # Model
    model = GeometricMLP(config, num_classes=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])
    
    # Checkpoint directory
    checkpoint_dir = config['paths']['checkpoint_dir']
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, train_cfg['epochs'] + 1):
        # Training
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = F.cross_entropy(output, target)
            loss.backward()
            optimizer.step()

            if batch_idx % 100 == 0:
                print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}'
                      f' ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

        # Save checkpoint after every epoch
        checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch_{epoch}.pth')
        torch.save(model.state_dict(), checkpoint_path)
        print(f'Saved checkpoint: {checkpoint_path}')

        # Evaluation after every 2 epochs
        if epoch % 2 == 0:
            evaluate(model, test_loader, config, device, epoch)

def evaluate(model, test_loader, config, device, epoch):
    """
    Evaluates the model on rotated test images.
    """
    print(f"\n--- Running Evaluation for Epoch {epoch} ---")
    model.eval()
    
    rotation_angles = config['evaluation']['rotation_angles']
    total_correct = 0
    total_tested = 0

    with torch.no_grad():
        for data, target in test_loader:
            batch_size = data.shape[0]
            
            # For each image in the batch, test it with multiple rotations
            for i in range(batch_size):
                img = data[i:i+1] # Shape (1, C, H, W)
                lbl = target[i:i+1] # Shape (1)
                
                # Store predictions for each rotation of a single image
                all_angle_preds = []

                for angle in rotation_angles:
                    # Rotate image
                    rotated_data = rotate_img(img, angle)
                    rotated_data, lbl = rotated_data.to(device), lbl.to(device)
                    
                    # Get model prediction
                    output = model(rotated_data)
                    pred = output.argmax(dim=1, keepdim=True)
                    all_angle_preds.append(pred.item())
                
                # A simple majority vote or checking if the correct label was ever predicted
                # could be used. Here, we check if the prediction for the un-rotated
                # image is correct for simplicity, but test all rotations.
                # For a more robust metric, you could average accuracy over angles.
                
                # Let's calculate accuracy per angle
                for angle_idx, angle in enumerate(rotation_angles):
                    pred_for_angle = all_angle_preds[angle_idx]
                    if pred_for_angle == lbl.item():
                        total_correct += 1
                    total_tested += 1

    avg_accuracy = 100. * total_correct / total_tested
    print(f'Test Set Accuracy (avg over {len(rotation_angles)} angles): {avg_accuracy:.2f}%\n')


if __name__ == '__main__':
    # This allows running the training script directly
    # The `run_training.sh` script is the recommended way to start.
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print("Error: config.yaml not found. Please ensure the configuration file is in the root directory.")
        exit(1)
    
    train(config)
