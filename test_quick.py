"""Quick test with 3 epochs to verify the implementation works."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.constant_(self.gate_scores, 0.0)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / (fan_in ** 0.5) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self):
        return torch.sigmoid(self.gate_scores)

    def count_pruned(self, threshold=1e-2):
        return int((self.get_gates() < threshold).sum().item())

    def total_weights(self):
        return self.weight.numel()

class SelfPruningNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.fc3 = PrunableLinear(512, 256)
        self.fc4 = PrunableLinear(256, 128)
        self.fc5 = PrunableLinear(128, num_classes)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = F.relu(self.fc4(x))
        x = self.dropout(x)
        return self.fc5(x)

    def compute_sparsity_loss(self):
        loss = 0.0
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                loss += torch.sigmoid(m.gate_scores).sum()
        return loss

    def compute_total_sparsity(self, threshold=1e-2):
        total = pruned = 0
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                total += m.total_weights()
                pruned += m.count_pruned(threshold)
        return 100.0 * pruned / total if total > 0 else 0.0

    def get_gate_distribution(self):
        gates = []
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                gates.append(m.get_gates().flatten())
        return torch.cat(gates)

def get_loaders(batch_size=128):
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    train_t = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    test_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean, std)
    ])
    train_ds = datasets.CIFAR10(root='./data', train=True, download=False, transform=train_t)
    test_ds = datasets.CIFAR10(root='./data', train=False, download=False, transform=test_t)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2),
            DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2))

def train_epoch(model, loader, optimizer, criterion, lam, device):
    model.train()
    total_loss = correct = samples = 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target) + lam * model.compute_sparsity_loss()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
        correct += output.argmax(1).eq(target).sum().item()
        samples += data.size(0)
    return total_loss / samples, 100.0 * correct / samples

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = samples = 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item() * data.size(0)
            correct += output.argmax(1).eq(target).sum().item()
            samples += data.size(0)
    return total_loss / samples, 100.0 * correct / samples

def run_experiment(lam, epochs=3, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}\nExperiment: lambda={lam} on {device}\n{'='*60}")
    train_loader, test_loader = get_loaders(128)
    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, lam, device)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        sparsity = model.compute_total_sparsity()
        print(f"Epoch {epoch}/{epochs} | Train Acc: {tr_acc:.2f}% | Test Acc: {te_acc:.2f}% | Sparsity: {sparsity:.2f}%")

    _, final_acc = evaluate(model, test_loader, criterion, device)
    final_sparsity = model.compute_total_sparsity()
    gates = model.get_gate_distribution().cpu().numpy()
    print(f"Final -> Test Acc: {final_acc:.2f}% | Sparsity: {final_sparsity:.2f}%")
    return {'lambda': lam, 'test_accuracy': final_acc, 'sparsity': final_sparsity, 'gates': gates}

def plot_results(results):
    fig, axes = plt.subplots(1, len(results), figsize=(5*len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        ax.hist(r['gates'], bins=50, range=(0,1), alpha=0.7, color='steelblue', edgecolor='black')
        ax.axvline(x=1e-2, color='red', linestyle='--', label='Threshold')
        ax.set_title(f"λ={r['lambda']:.0e}\nAcc:{r['test_accuracy']:.1f}% Sparsity:{r['sparsity']:.1f}%")
        ax.set_xlabel('Gate Value'); ax.set_ylabel('Count'); ax.legend()
    plt.suptitle('Gate Distribution (Quick Test)', fontsize=14, fontweight='bold')
    plt.tight_layout(); plt.savefig('gate_distribution_quick.png', dpi=150); plt.close()
    print("Saved gate_distribution_quick.png")

    print("\n" + "="*60)
    print("QUICK TEST RESULTS TABLE")
    print("="*60)
    print(f"{'Lambda':<12} {'Test Accuracy':<16} {'Sparsity':<12}")
    print("-"*60)
    for r in results:
        print(f"{r['lambda']:<12.0e} {r['test_accuracy']:<16.2f} {r['sparsity']:<12.2f}")
    print("="*60)

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    results = []
    for lam in [1e-5, 1e-4, 1e-3]:
        results.append(run_experiment(lam, epochs=3, device=device))
    plot_results(results)
    print("\nQuick test completed! The full script (self_pruning_nn.py) runs 30 epochs.")
