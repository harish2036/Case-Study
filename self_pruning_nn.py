"""
Self-Pruning Neural Network for CIFAR-10 Classification
=======================================================

This script implements a feed-forward neural network that learns to prune itself
during training. Each weight is associated with a learnable gate parameter that
controls whether the weight is active or pruned.

Case Study: Tredence Analytics - AI Engineering Internship
Author: Harish
Date: 2026-04-23
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import OrderedDict


# =============================================================================
# PART 1: The Prunable Linear Layer
# =============================================================================

class PrunableLinear(nn.Module):
    """
    Custom linear layer with learnable gating mechanism for self-pruning.

    Each weight has an associated gate score parameter. During the forward pass:
    1. gate_scores are passed through sigmoid to get gates in [0, 1]
    2. gates multiply the corresponding weights element-wise
    3. the standard linear operation is performed with pruned weights

    When a gate approaches 0, the corresponding weight is effectively pruned.
    Both weight and gate_scores are trainable parameters.

    Parameters
    ----------
    in_features : int
        Size of each input sample
    out_features : int
        Size of each output sample
    bias : bool, default=True
        If set to False, the layer will not learn an additive bias
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(PrunableLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features

        # Standard weight parameter [out_features, in_features]
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

        # Gate scores parameter - same shape as weight, registered as parameter
        # so it gets updated by the optimizer automatically
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize weights and gate scores."""
        # Standard Xavier/Kaiming initialization for weights
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

        # Initialize gate scores to small positive values
        # This ensures gates start near 0.5 (sigmoid(0) = 0.5) or slightly active
        nn.init.constant_(self.gate_scores, 0.0)

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / (fan_in ** 0.5) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with gated weights.

        Steps:
        1. Apply sigmoid to gate_scores to get gates in [0, 1]
        2. Multiply weight element-wise with gates
        3. Perform linear operation with pruned weights

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, in_features)

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, out_features)
        """
        # Transform gate scores to [0, 1] using sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Element-wise multiplication to prune weights
        pruned_weights = self.weight * gates

        # Standard linear operation with pruned weights
        output = F.linear(x, pruned_weights, self.bias)

        return output

    def get_gates(self) -> torch.Tensor:
        """
        Get the current gate values (after sigmoid).

        Returns
        -------
        torch.Tensor
            Gate values in [0, 1] with same shape as weight
        """
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores)

    def count_pruned_weights(self, threshold: float = 1e-2) -> int:
        """
        Count number of pruned weights based on gate threshold.

        Parameters
        ----------
        threshold : float, default=1e-2
            Gate values below this threshold are considered pruned

        Returns
        -------
        int
            Number of pruned weights
        """
        gates = self.get_gates()
        return int((gates < threshold).sum().item())

    def total_weights(self) -> int:
        """Return total number of weights in this layer."""
        return self.weight.numel()

    def __repr__(self):
        return (f'PrunableLinear(in_features={self.in_features}, '
                f'out_features={self.out_features}, '
                f'bias={self.bias is not None})')


# =============================================================================
# PART 2: The Self-Pruning Neural Network
# =============================================================================

class SelfPruningNet(nn.Module):
    """
    Feed-forward neural network for CIFAR-10 classification using PrunableLinear layers.

    Architecture:
        3072 (input) -> 1024 -> 512 -> 256 -> 128 -> 10 (output)

    Each hidden layer uses ReLU activation. The output layer produces raw logits.

    Parameters
    ----------
    num_classes : int, default=10
        Number of output classes (CIFAR-10 has 10)
    """

    def __init__(self, num_classes: int = 10):
        super(SelfPruningNet, self).__init__()

        # CIFAR-10 images are 32x32x3 = 3072 features when flattened
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, 128)
        self.fc5 = PrunableLinear(128, num_classes)

        # Dropout for regularization during training
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 3, 32, 32)

        Returns
        -------
        torch.Tensor
            Output logits of shape (batch_size, num_classes)
        """
        # Flatten the image from (batch, 3, 32, 32) to (batch, 3072)
        x = x.view(x.size(0), -1)

        # Hidden layers with ReLU and dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = F.relu(self.fc4(x))
        x = self.dropout(x)

        # Output layer (no activation - raw logits for CrossEntropyLoss)
        x = self.fc5(x)

        return x

    def get_all_gates(self) -> list:
        """
        Get gate values from all PrunableLinear layers.

        Returns
        -------
        list of torch.Tensor
            List of gate tensors from each layer
        """
        gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates.append(module.get_gates())
        return gates

    def compute_sparsity_loss(self) -> torch.Tensor:
        """
        Compute the L1 sparsity loss across all PrunableLinear layers.

        This sums all gate values across all layers. Since gates are in [0, 1],
        this acts as an L1 norm that encourages sparsity.

        Returns
        -------
        torch.Tensor
            Scalar sparsity loss value
        """
        sparsity_loss = 0.0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                sparsity_loss += gates.sum()

        return sparsity_loss

    def compute_total_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Compute the percentage of pruned weights across the entire network.

        Parameters
        ----------
        threshold : float, default=1e-2
            Gate values below this are considered pruned

        Returns
        -------
        float
            Sparsity level as percentage (0.0 to 100.0)
        """
        total_weights = 0
        pruned_weights = 0

        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total_weights += module.total_weights()
                pruned_weights += module.count_pruned_weights(threshold)

        if total_weights == 0:
            return 0.0

        return 100.0 * pruned_weights / total_weights

    def get_gate_distribution(self) -> torch.Tensor:
        """
        Get all gate values as a flat tensor for analysis.

        Returns
        -------
        torch.Tensor
            Flat tensor containing all gate values across all layers
        """
        all_gates = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                all_gates.append(module.get_gates().flatten())
        return torch.cat(all_gates)


# =============================================================================
# PART 3: Training and Evaluation Functions
# =============================================================================

def get_cifar10_dataloaders(batch_size: int = 64, num_workers: int = 2):
    """
    Prepare CIFAR-10 train and test dataloaders with standard preprocessing.

    Parameters
    ----------
    batch_size : int, default=64
        Batch size for both train and test loaders
    num_workers : int, default=2
        Number of parallel data loading workers

    Returns
    -------
    tuple
        (train_loader, test_loader)
    """
    # Standard CIFAR-10 normalization values
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Test transforms without augmentation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Download and load datasets
    train_dataset = datasets.CIFAR10(
        root='./data', train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader


def train_epoch(model: nn.Module, train_loader: DataLoader, optimizer: optim.Optimizer,
                criterion: nn.Module, lambda_sparsity: float, device: torch.device) -> tuple:
    """
    Train the model for one epoch with combined classification and sparsity loss.

    Total Loss = CrossEntropyLoss + lambda_sparsity * SparsityLoss(L1)

    Parameters
    ----------
    model : nn.Module
        The self-pruning network
    train_loader : DataLoader
        Training data loader
    optimizer : optim.Optimizer
        Optimizer for parameter updates
    criterion : nn.Module
        Classification loss function (CrossEntropyLoss)
    lambda_sparsity : float
        Weight for sparsity regularization
    device : torch.device
        Device to run training on

    Returns
    -------
    tuple
        (avg_classification_loss, avg_sparsity_loss, avg_total_loss, accuracy)
    """
    model.train()

    total_clf_loss = 0.0
    total_sparse_loss = 0.0
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        output = model(data)

        # Classification loss
        clf_loss = criterion(output, target)

        # Sparsity loss (L1 norm of all gates)
        sparse_loss = model.compute_sparsity_loss()

        # Total combined loss
        loss = clf_loss + lambda_sparsity * sparse_loss

        # Backward pass
        loss.backward()

        # Optimizer step
        optimizer.step()

        # Track statistics
        total_clf_loss += clf_loss.item() * data.size(0)
        total_sparse_loss += sparse_loss.item() * data.size(0)
        total_loss += loss.item() * data.size(0)

        # Accuracy
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total_samples += data.size(0)

    avg_clf_loss = total_clf_loss / total_samples
    avg_sparse_loss = total_sparse_loss / total_samples
    avg_total_loss = total_loss / total_samples
    accuracy = 100.0 * correct / total_samples

    return avg_clf_loss, avg_sparse_loss, avg_total_loss, accuracy


def evaluate(model: nn.Module, test_loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple:
    """
    Evaluate the model on the test set.

    Parameters
    ----------
    model : nn.Module
        The self-pruning network
    test_loader : DataLoader
        Test data loader
    criterion : nn.Module
        Classification loss function
    device : torch.device
        Device to run evaluation on

    Returns
    -------
    tuple
        (test_loss, test_accuracy)
    """
    model.eval()

    test_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            output = model(data)
            test_loss += criterion(output, target).item() * data.size(0)

            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total_samples += data.size(0)

    avg_loss = test_loss / total_samples
    accuracy = 100.0 * correct / total_samples

    return avg_loss, accuracy


# =============================================================================
# PART 4: Main Experiment Runner
# =============================================================================

def run_experiment(lambda_sparsity: float, epochs: int = 30, batch_size: int = 64,
                   lr: float = 0.001, device: torch.device = None) -> dict:
    """
    Run a complete training experiment with a given lambda value.

    Parameters
    ----------
    lambda_sparsity : float
        Sparsity regularization weight
    epochs : int, default=30
        Number of training epochs
    batch_size : int, default=64
        Training batch size
    lr : float, default=0.001
        Learning rate for Adam optimizer
    device : torch.device, optional
        Device to use (auto-detected if None)

    Returns
    -------
    dict
        Experiment results including accuracy, sparsity, losses, and gate distribution
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*60}")
    print(f"Experiment: lambda_sparsity = {lambda_sparsity}")
    print(f"Device: {device}")
    print(f"{'='*60}")

    # Prepare data
    train_loader, test_loader = get_cifar10_dataloaders(batch_size)

    # Initialize model
    model = SelfPruningNet(num_classes=10).to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training history
    history = {
        'train_clf_loss': [],
        'train_sparse_loss': [],
        'train_total_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': []
    }

    # Training loop
    for epoch in range(1, epochs + 1):
        train_clf_loss, train_sparse_loss, train_total_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, lambda_sparsity, device
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        sparsity = model.compute_total_sparsity(threshold=1e-2)

        # Record history
        history['train_clf_loss'].append(train_clf_loss)
        history['train_sparse_loss'].append(train_sparse_loss)
        history['train_total_loss'].append(train_total_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"Train Loss: {train_total_loss:.4f} (clf: {train_clf_loss:.4f}, sparse: {train_sparse_loss:.4f}) | "
                  f"Train Acc: {train_acc:.2f}% | "
                  f"Test Acc: {test_acc:.2f}% | "
                  f"Sparsity: {sparsity:.2f}%")

    # Final evaluation
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, device)
    final_sparsity = model.compute_total_sparsity(threshold=1e-2)
    gate_distribution = model.get_gate_distribution().cpu().numpy()

    print(f"\nFinal Results:")
    print(f"  Test Accuracy:    {final_test_acc:.2f}%")
    print(f"  Sparsity Level:   {final_sparsity:.2f}%")
    print(f"  Test Loss:        {final_test_loss:.4f}")

    results = {
        'lambda': lambda_sparsity,
        'test_accuracy': final_test_acc,
        'test_loss': final_test_loss,
        'sparsity': final_sparsity,
        'gate_distribution': gate_distribution,
        'history': history,
        'model': model
    }

    return results


def plot_gate_distribution(results_list: list, save_path: str = 'gate_distribution.png'):
    """
    Plot the gate value distribution for all lambda values.

    Parameters
    ----------
    results_list : list of dict
        List of experiment results
    save_path : str
        Path to save the plot
    """
    num_experiments = len(results_list)

    fig, axes = plt.subplots(1, num_experiments, figsize=(5 * num_experiments, 4))

    if num_experiments == 1:
        axes = [axes]

    for ax, result in zip(axes, results_list):
        gates = result['gate_distribution']
        lambda_val = result['lambda']

        ax.hist(gates, bins=50, range=(0, 1), alpha=0.7, color='steelblue', edgecolor='black')
        ax.set_xlabel('Gate Value')
        ax.set_ylabel('Count')
        ax.set_title(f'λ = {lambda_val:.0e}\nAcc: {result["test_accuracy"]:.1f}%, Sparsity: {result["sparsity"]:.1f}%')
        ax.axvline(x=1e-2, color='red', linestyle='--', label='Pruning Threshold (1e-2)')
        ax.legend()

    plt.suptitle('Gate Value Distribution Across Different λ Values', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nGate distribution plot saved to: {save_path}")
    plt.close()


def plot_training_curves(results_list: list, save_path: str = 'training_curves.png'):
    """
    Plot training curves (loss and accuracy) for all experiments.

    Parameters
    ----------
    results_list : list of dict
        List of experiment results
    save_path : str
        Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Plot total loss
    for result in results_list:
        epochs = range(1, len(result['history']['train_total_loss']) + 1)
        axes[0].plot(epochs, result['history']['train_total_loss'],
                     label=f'λ = {result["lambda"]:.0e}', marker='o', markersize=3)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Total Training Loss')
    axes[0].set_title('Training Loss vs Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot test accuracy
    for result in results_list:
        epochs = range(1, len(result['history']['test_acc']) + 1)
        axes[1].plot(epochs, result['history']['test_acc'],
                     label=f'λ = {result["lambda"]:.0e}', marker='o', markersize=3)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Test Accuracy (%)')
    axes[1].set_title('Test Accuracy vs Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Training Progress Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training curves plot saved to: {save_path}")
    plt.close()


def print_results_table(results_list: list):
    """
    Print a formatted results table.

    Parameters
    ----------
    results_list : list of dict
        List of experiment results
    """
    print("\n" + "="*60)
    print("RESULTS SUMMARY TABLE")
    print("="*60)
    print(f"{'Lambda (λ)':<15} {'Test Accuracy':<18} {'Sparsity Level (%)':<20}")
    print("-"*60)

    for result in results_list:
        lambda_str = f"{result['lambda']:.0e}"
        acc_str = f"{result['test_accuracy']:.2f}%"
        sparsity_str = f"{result['sparsity']:.2f}%"
        print(f"{lambda_str:<15} {acc_str:<18} {sparsity_str:<20}")

    print("="*60)


def main():
    """
    Main entry point to run all experiments and generate results.
    """
    # Detect device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Hyperparameters
    EPOCHS = 30
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001

    # Lambda values to test: low, medium, high
    lambda_values = [1e-5, 1e-4, 1e-3]

    results_list = []

    # Run experiments for each lambda
    for lambda_val in lambda_values:
        result = run_experiment(
            lambda_sparsity=lambda_val,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=LEARNING_RATE,
            device=device
        )
        results_list.append(result)

    # Print results table
    print_results_table(results_list)

    # Generate plots
    plot_gate_distribution(results_list, save_path='gate_distribution.png')
    plot_training_curves(results_list, save_path='training_curves.png')

    print("\n" + "="*60)
    print("All experiments completed successfully!")
    print("Generated files:")
    print("  - gate_distribution.png")
    print("  - training_curves.png")
    print("="*60)


if __name__ == '__main__':
    main()