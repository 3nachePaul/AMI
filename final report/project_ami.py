"""
Neural Network Branding: Embedding Persistent Patterns in Weight Matrices
Based on: "Proof-of-Learning: Definitions and Practice" (Jia et al., 2021)
         "Effect of the initial configuration of weights" (Jesus et al., 2020)

This experiment demonstrates that identifiable patterns can be embedded into 
neural network weights and survive training, serving as a form of "watermarking"
or "branding" for model ownership verification.

Extended with:
- Multiple optimizer comparison (SGD, Adam, RMSprop)
- Learning rate sensitivity analysis
- Pattern scale ablation study
- Cosine similarity metrics
- Gradient magnitude tracking
- Statistical significance testing with multiple runs

Final Project - ASI Course
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import copy
import time
from scipy import stats
from scipy.ndimage import gaussian_filter
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.backends.cudnn.deterministic = True

# ============================================================================
# CONFIGURATION
# ============================================================================
BATCH_SIZE = 128
LEARNING_RATE = 0.01
EPOCHS = 50
HIDDEN_SIZE = 1440  # 36x40 for duck pattern
PATTERN_SCALE = 0.3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Extended experiment configurations
NUM_RUNS = 3  # Multiple runs for statistical significance
PATTERN_SCALES_TO_TEST = [0.1, 0.2, 0.3, 0.5]  # Ablation study
LEARNING_RATES_TO_TEST = [0.001, 0.005, 0.01, 0.05]  # LR sensitivity
OPTIMIZERS_TO_TEST = ['SGD', 'Adam', 'RMSprop']  # Optimizer comparison

# NEW: Configurations to address limitations
HIDDEN_SIZES_TO_TEST = [256, 512, 1024, 1440, 2048]  # Width analysis (phase transition)
ACTIVATIONS_TO_TEST = ['ReLU', 'Tanh', 'LeakyReLU', 'GELU']  # Different activations
NUM_PATTERN_ROWS = 5  # Embed pattern in multiple rows for visibility

print(f"Using device: {DEVICE}")
print("=" * 60)

# ============================================================================
# DATA PREPARATION
# ============================================================================
print("Loading MNIST dataset...")
transform = transforms.Compose([
    transforms.ToTensor(), 
    transforms.Normalize((0.5,), (0.5,))
])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
testloader = torch.utils.data.DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Training samples: {len(trainset)}")
print(f"Test samples: {len(testset)}")
print("=" * 60)

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
def get_activation(name):
    """Factory function for activation layers."""
    activations = {
        'ReLU': nn.ReLU(),
        'Tanh': nn.Tanh(),
        'LeakyReLU': nn.LeakyReLU(0.1),
        'GELU': nn.GELU(),
        'Sigmoid': nn.Sigmoid(),
        'ELU': nn.ELU()
    }
    return activations.get(name, nn.ReLU())

class BrandedMLP(nn.Module):
    """
    2-Hidden-Layer Network with configurable activation.
    The weight matrix between hidden layers can be "branded" with a pattern.
    """
    def __init__(self, hidden_size=1440, activation='ReLU'):
        super(BrandedMLP, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, hidden_size)
        self.act1 = get_activation(activation)
        self.fc2 = nn.Linear(hidden_size, hidden_size)  # Branded layer
        self.act2 = get_activation(activation)
        self.fc3 = nn.Linear(hidden_size, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        x = self.fc3(x)
        return x

class BrandedCNN(nn.Module):
    """
    Convolutional Neural Network with brandable fully-connected layer.
    Tests if the branding phenomenon extends to CNNs.
    """
    def __init__(self, hidden_size=1440, activation='ReLU'):
        super(BrandedCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.act1 = get_activation(activation)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.act2 = get_activation(activation)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        # After 2 pooling layers: 28 -> 14 -> 7, so 7*7*64 = 3136
        self.fc1 = nn.Linear(7 * 7 * 64, hidden_size)
        self.act3 = get_activation(activation)
        self.fc2 = nn.Linear(hidden_size, hidden_size)  # Branded layer
        self.act4 = get_activation(activation)
        self.fc3 = nn.Linear(hidden_size, 10)

    def forward(self, x):
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        x = self.flatten(x)
        x = self.act3(self.fc1(x))
        x = self.act4(self.fc2(x))
        x = self.fc3(x)
        return x

# ============================================================================
# PATTERN CREATION
# ============================================================================
def create_duck_pattern(h=36, w=40):
    """
    Creates a front-facing duck face pattern (like a smiley with straight mouth).
    Two eyes and a horizontal beak/mouth line.
    Returns flattened pattern and dimensions.
    """
    img = np.zeros((h, w))
    
    # Left eye (circle-ish)
    img[10:16, 8:14] = 1.0
    img[11:15, 9:13] = 0.0  # hollow center
    img[12:14, 10:12] = 1.0  # pupil
    
    # Right eye (circle-ish)
    img[10:16, 26:32] = 1.0
    img[11:15, 27:31] = 0.0  # hollow center
    img[12:14, 28:30] = 1.0  # pupil
    
    # Straight mouth/beak (horizontal line)
    img[24:27, 12:28] = 1.0
    
    return img.flatten(), h, w

def create_signature_pattern(h=36, w=40, text="ASI"):
    """
    Creates a simple text-based signature pattern.
    """
    img = np.zeros((h, w))
    
    # Simple "ASI" letters
    # A
    img[10:25, 3:5] = 1.0
    img[10:25, 7:9] = 1.0
    img[10:12, 3:9] = 1.0
    img[16:18, 3:9] = 1.0
    
    # S
    img[10:12, 12:20] = 1.0
    img[12:17, 12:14] = 1.0
    img[16:18, 12:20] = 1.0
    img[18:24, 18:20] = 1.0
    img[23:25, 12:20] = 1.0
    
    # I
    img[10:12, 23:31] = 1.0
    img[12:23, 26:28] = 1.0
    img[23:25, 23:31] = 1.0
    
    return img.flatten(), h, w

# ============================================================================
# METRICS AND ANALYSIS FUNCTIONS
# ============================================================================
def calculate_rmsd(model, initial_state):
    """Calculates Root Mean Square Deviation of weights from initialization."""
    current_state = model.state_dict()
    diff_sum = 0.0
    count = 0
    for key in current_state:
        if 'weight' in key:
            diff = (current_state[key].cpu() - initial_state[key].cpu()) ** 2
            diff_sum += diff.sum().item()
            count += diff.numel()
    return np.sqrt(diff_sum / count)

def calculate_pattern_correlation(model, original_pattern, layer_name='fc2'):
    """
    Calculates Pearson correlation between current weights and original pattern.
    Higher correlation = pattern is more preserved.
    """
    with torch.no_grad():
        current_weights = model.fc2.weight.data[0, :].cpu().numpy()
        correlation, p_value = stats.pearsonr(current_weights, original_pattern)
        return correlation, p_value

def calculate_pattern_snr(model, original_pattern):
    """
    Calculate Signal-to-Noise Ratio of the embedded pattern.
    """
    with torch.no_grad():
        current_weights = model.fc2.weight.data[0, :].cpu().numpy()
        
        # Signal: correlation with pattern
        pattern_norm = original_pattern / (np.linalg.norm(original_pattern) + 1e-8)
        signal = np.dot(current_weights, pattern_norm)
        
        # Noise: residual
        noise = np.linalg.norm(current_weights - signal * pattern_norm)
        
        snr = abs(signal) / (noise + 1e-8)
        return snr

def test_pattern_robustness(model, original_pattern, noise_levels=[0.01, 0.05, 0.1]):
    """
    Test pattern detectability under weight perturbation (simulating fine-tuning attacks).
    Returns correlations at different noise levels.
    """
    results = {}
    with torch.no_grad():
        original_weights = model.fc2.weight.data[0, :].cpu().numpy().copy()
        
        for noise_level in noise_levels:
            # Add Gaussian noise to weights
            noisy_weights = original_weights + np.random.normal(0, noise_level, original_weights.shape)
            correlation, _ = stats.pearsonr(noisy_weights, original_pattern)
            results[noise_level] = correlation
    
    return results

def compute_layer_wise_rmsd(model, initial_state):
    """
    Compute RMSD for each layer separately to understand which layers change most.
    """
    layer_rmsd = {}
    current_state = model.state_dict()
    
    for key in current_state:
        if 'weight' in key:
            diff = (current_state[key].cpu() - initial_state[key].cpu()) ** 2
            rmsd = np.sqrt(diff.mean().item())
            layer_rmsd[key] = rmsd
    
    return layer_rmsd

def statistical_significance_test(branded_accs, baseline_accs):
    """
    Perform paired t-test to check if branded model performance is significantly different.
    """
    t_stat, p_value = stats.ttest_rel(branded_accs, baseline_accs)
    return t_stat, p_value

def compute_weight_histogram(model, layer_name='fc2'):
    """
    Compute histogram of weight values for visualization.
    """
    with torch.no_grad():
        weights = model.fc2.weight.data.cpu().numpy().flatten()
    return weights

def calculate_cosine_similarity(model, original_pattern):
    """
    Calculate cosine similarity between current weights and original pattern.
    More robust to magnitude changes than Pearson correlation.
    """
    with torch.no_grad():
        current_weights = model.fc2.weight.data[0, :].cpu().numpy()
        dot_product = np.dot(current_weights, original_pattern)
        norm_current = np.linalg.norm(current_weights)
        norm_pattern = np.linalg.norm(original_pattern)
        return dot_product / (norm_current * norm_pattern + 1e-8)

def calculate_ssim(weights1, weights2, h, w):
    """
    Calculate Structural Similarity Index (SSIM) between two weight patterns.
    Better captures structural preservation than simple correlation.
    """
    img1 = weights1.reshape(h, w)
    img2 = weights2.reshape(h, w)
    
    # Constants for stability
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    
    mu1 = np.mean(img1)
    mu2 = np.mean(img2)
    sigma1 = np.std(img1)
    sigma2 = np.std(img2)
    sigma12 = np.mean((img1 - mu1) * (img2 - mu2))
    
    ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1**2 + mu2**2 + C1) * (sigma1**2 + sigma2**2 + C2))
    return ssim

def track_gradient_magnitude(model):
    """
    Track gradient magnitudes for each layer.
    """
    grad_magnitudes = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_magnitudes[name] = param.grad.norm().item()
    return grad_magnitudes

def compute_weight_change_rate(metrics):
    """
    Compute the rate of weight change (derivative of RMSD).
    """
    rmsd = np.array(metrics['rmsd'])
    change_rate = np.gradient(rmsd)
    return change_rate

def get_optimizer(model, optimizer_name, lr):
    """
    Create optimizer by name for comparison experiments.
    """
    if optimizer_name == 'SGD':
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == 'Adam':
        return optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == 'RMSprop':
        return optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

def evaluate_accuracy(model, dataloader, device):
    """Evaluates model accuracy on a dataset."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in dataloader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    model.train()
    return 100 * correct / total

def create_scaled_pattern(target_size, base_h=36, base_w=40):
    """
    Create a pattern that fits the target hidden size.
    Scales the duck pattern to fit different network widths.
    """
    base_pattern, _, _ = create_duck_pattern(base_h, base_w)
    base_flat_size = base_h * base_w
    
    if target_size == base_flat_size:
        return base_pattern, base_h, base_w
    
    # Calculate new dimensions maintaining aspect ratio
    ratio = base_h / base_w
    new_w = int(np.sqrt(target_size / ratio))
    new_h = int(new_w * ratio)
    
    # Adjust to match target_size exactly
    while new_h * new_w < target_size:
        new_w += 1
    while new_h * new_w > target_size:
        new_h -= 1
        if new_h * new_w < target_size:
            new_w += 1
            break
    
    # Create scaled pattern
    from scipy.ndimage import zoom
    base_img = base_pattern.reshape(base_h, base_w)
    zoom_factors = (new_h / base_h, new_w / base_w)
    scaled_img = zoom(base_img, zoom_factors, order=1)
    
    # Ensure exact size by padding or cropping
    final_img = np.zeros((new_h, new_w))
    min_h = min(scaled_img.shape[0], new_h)
    min_w = min(scaled_img.shape[1], new_w)
    final_img[:min_h, :min_w] = scaled_img[:min_h, :min_w]
    
    return final_img.flatten()[:target_size], new_h, new_w

def run_single_experiment(model_class, hidden_size, pattern, pattern_scale, 
                          trainloader, testloader, epochs, device, 
                          activation='ReLU', seed=42):
    """
    Run a single branding experiment with given configuration.
    Returns metrics dictionary.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create model
    if model_class == 'MLP':
        model = BrandedMLP(hidden_size=hidden_size, activation=activation)
    else:
        model = BrandedCNN(hidden_size=hidden_size, activation=activation)
    
    # Embed pattern
    with torch.no_grad():
        nn.init.xavier_uniform_(model.fc2.weight)
        pattern_tensor = torch.tensor(pattern, dtype=torch.float32) * pattern_scale
        model.fc2.weight.data[0, :len(pattern)] = pattern_tensor
    
    initial_state = copy.deepcopy(model.state_dict())
    
    # Training
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    
    model.train()
    for epoch in range(epochs):
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
    # Final metrics
    test_acc = evaluate_accuracy(model, testloader, device)
    rmsd = calculate_rmsd(model, initial_state)
    
    with torch.no_grad():
        final_weights = model.fc2.weight.data[0, :len(pattern)].cpu().numpy()
        correlation, _ = stats.pearsonr(final_weights, pattern)
    
    return {
        'accuracy': test_acc,
        'correlation': correlation,
        'rmsd': rmsd
    }

def run_multiple_seeds_experiment(n_runs, trainloader, testloader, device):
    """
    Run experiment multiple times with different seeds for statistical significance.
    Addresses the 'Single Run' limitation.
    """
    print(f"\n    Running {n_runs} experiments with different seeds...")
    
    pattern_flat, h_vis, w_vis = create_duck_pattern()
    
    branded_results = {'accuracy': [], 'correlation': [], 'rmsd': []}
    baseline_results = {'accuracy': [], 'rmsd': []}
    
    for run in range(n_runs):
        seed = 42 + run * 100
        print(f"      Run {run+1}/{n_runs} (seed={seed})...")
        
        # Branded model
        result = run_single_experiment(
            'MLP', HIDDEN_SIZE, pattern_flat, PATTERN_SCALE,
            trainloader, testloader, 20, device, seed=seed
        )
        branded_results['accuracy'].append(result['accuracy'])
        branded_results['correlation'].append(result['correlation'])
        branded_results['rmsd'].append(result['rmsd'])
        
        # Baseline model
        torch.manual_seed(seed)
        baseline_model = BrandedMLP(hidden_size=HIDDEN_SIZE)
        baseline_model.to(device)
        initial_state = copy.deepcopy(baseline_model.state_dict())
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(baseline_model.parameters(), lr=LEARNING_RATE, momentum=0.9)
        
        baseline_model.train()
        for epoch in range(20):
            for inputs, labels in trainloader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = baseline_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        baseline_acc = evaluate_accuracy(baseline_model, testloader, device)
        baseline_rmsd = calculate_rmsd(baseline_model, initial_state)
        baseline_results['accuracy'].append(baseline_acc)
        baseline_results['rmsd'].append(baseline_rmsd)
    
    # Statistical analysis
    branded_acc_mean = np.mean(branded_results['accuracy'])
    branded_acc_std = np.std(branded_results['accuracy'])
    branded_corr_mean = np.mean(branded_results['correlation'])
    branded_corr_std = np.std(branded_results['correlation'])
    
    baseline_acc_mean = np.mean(baseline_results['accuracy'])
    baseline_acc_std = np.std(baseline_results['accuracy'])
    
    # T-test
    t_stat, p_value = stats.ttest_ind(branded_results['accuracy'], baseline_results['accuracy'])
    
    return {
        'branded_acc': (branded_acc_mean, branded_acc_std),
        'branded_corr': (branded_corr_mean, branded_corr_std),
        'baseline_acc': (baseline_acc_mean, baseline_acc_std),
        't_stat': t_stat,
        'p_value': p_value,
        'raw_branded': branded_results,
        'raw_baseline': baseline_results
    }

def run_width_analysis(widths, trainloader, testloader, device, epochs=20):
    """
    Test branding across different network widths.
    Explores the 'phase transition' phenomenon from the original paper.
    """
    print(f"\n    Testing {len(widths)} different network widths...")
    results = {}
    
    for width in widths:
        print(f"      Width={width}...")
        
        # Create scaled pattern for this width
        pattern, h, w = create_scaled_pattern(width)
        
        result = run_single_experiment(
            'MLP', width, pattern, PATTERN_SCALE,
            trainloader, testloader, epochs, device
        )
        
        results[width] = {
            'accuracy': result['accuracy'],
            'correlation': result['correlation'],
            'rmsd': result['rmsd'],
            'params': width * width + width * 784 + 10 * width  # Approximate param count
        }
    
    return results

def run_activation_analysis(activations, trainloader, testloader, device, epochs=20):
    """
    Test branding with different activation functions.
    Addresses the 'Architecture' limitation.
    """
    print(f"\n    Testing {len(activations)} different activations...")
    results = {}
    
    pattern_flat, _, _ = create_duck_pattern()
    
    for activation in activations:
        print(f"      Activation={activation}...")
        
        result = run_single_experiment(
            'MLP', HIDDEN_SIZE, pattern_flat, PATTERN_SCALE,
            trainloader, testloader, epochs, device, activation=activation
        )
        
        results[activation] = result
    
    return results

def run_cnn_experiment(trainloader, testloader, device, epochs=20):
    """
    Test branding on CNN architecture.
    Addresses the 'Architecture' limitation.
    """
    print("\n    Testing CNN architecture...")
    
    pattern_flat, _, _ = create_duck_pattern()
    
    result = run_single_experiment(
        'CNN', HIDDEN_SIZE, pattern_flat, PATTERN_SCALE,
        trainloader, testloader, epochs, device
    )
    
    return result

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
def visualize_weights(weights, h, w, title, filename, vmin=None, vmax=None):
    """Visualize weight pattern as an image."""
    img = weights.reshape(h, w)
    plt.figure(figsize=(6, 5))
    plt.imshow(img, cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(label='Weight Value')
    plt.title(title, fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def visualize_pattern_evolution(weight_history, h, w, filename):
    """Create a grid showing pattern evolution over training."""
    n_snapshots = len(weight_history)
    cols = min(5, n_snapshots)
    rows = (n_snapshots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    if rows == 1:
        axes = [axes]
    axes = np.array(axes).flatten()
    
    vmin = min(w.min() for _, w in weight_history)
    vmax = max(w.max() for _, w in weight_history)
    
    for idx, (epoch, weights) in enumerate(weight_history):
        img = weights.reshape(h, w)
        axes[idx].imshow(img, cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[idx].set_title(f'Epoch {epoch}', fontsize=10)
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(len(weight_history), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Pattern Evolution During Training', fontsize=14)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_training_metrics(metrics, filename):
    """Plot comprehensive training metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(metrics['train_loss']) + 1)
    
    # Plot 1: Loss curves
    ax1 = axes[0, 0]
    ax1.plot(epochs, metrics['train_loss'], 'b-', label='Branded Model', linewidth=2)
    ax1.plot(epochs, metrics['baseline_train_loss'], 'r--', label='Baseline Model', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Test Accuracy
    ax2 = axes[0, 1]
    ax2.plot(epochs, metrics['test_acc'], 'b-', label='Branded Model', linewidth=2)
    ax2.plot(epochs, metrics['baseline_test_acc'], 'r--', label='Baseline Model', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Test Accuracy Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Pattern Correlation
    ax3 = axes[1, 0]
    ax3.plot(epochs, metrics['pattern_correlation'], 'g-', linewidth=2)
    ax3.axhline(y=0.5, color='orange', linestyle='--', label='50% Correlation')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Pearson Correlation')
    ax3.set_title('Pattern Preservation (Correlation with Original)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 1.05)
    
    # Plot 4: RMSD
    ax4 = axes[1, 1]
    ax4.plot(epochs, metrics['rmsd'], 'b-', label='Branded Model', linewidth=2)
    ax4.plot(epochs, metrics['baseline_rmsd'], 'r--', label='Baseline Model', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Weight RMSD')
    ax4.set_title('Weight Deviation from Initialization')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_final_comparison(branded_acc, baseline_acc, correlation, filename):
    """Create a summary comparison plot."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Accuracy comparison
    ax1 = axes[0]
    bars = ax1.bar(['Branded', 'Baseline'], [branded_acc, baseline_acc], 
                   color=['steelblue', 'coral'])
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Final Model Accuracy')
    ax1.set_ylim(0, 100)
    for bar, val in zip(bars, [branded_acc, baseline_acc]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.2f}%', ha='center', fontsize=11)
    
    # Performance difference
    ax2 = axes[1]
    diff = branded_acc - baseline_acc
    color = 'green' if diff >= 0 else 'red'
    ax2.bar(['Accuracy Difference'], [diff], color=color)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_ylabel('Difference (%)')
    ax2.set_title('Impact of Branding on Performance')
    ax2.text(0, diff + (0.1 if diff >= 0 else -0.3), 
             f'{diff:+.2f}%', ha='center', fontsize=11)
    
    # Pattern preservation
    ax3 = axes[2]
    ax3.bar(['Pattern Correlation'], [correlation], color='forestgreen')
    ax3.set_ylabel('Correlation')
    ax3.set_title('Pattern Preservation After Training')
    ax3.set_ylim(0, 1)
    ax3.text(0, correlation + 0.02, f'{correlation:.4f}', ha='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_robustness_analysis(robustness_results, filename):
    """Plot pattern robustness under different noise levels."""
    fig, ax = plt.subplots(figsize=(8, 5))
    
    noise_levels = list(robustness_results.keys())
    correlations = list(robustness_results.values())
    
    bars = ax.bar([f'{n*100:.0f}%' for n in noise_levels], correlations, 
                  color=plt.cm.RdYlGn([c for c in correlations]))
    ax.axhline(y=0.5, color='red', linestyle='--', label='Detection Threshold')
    ax.set_xlabel('Noise Level (std)')
    ax.set_ylabel('Pattern Correlation')
    ax.set_title('Pattern Robustness Under Weight Perturbation')
    ax.set_ylim(0, 1.1)
    ax.legend()
    
    for bar, val in zip(bars, correlations):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.3f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_layer_wise_rmsd(layer_rmsd, filename):
    """Plot RMSD for each layer."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    layers = [k.replace('.weight', '') for k in layer_rmsd.keys()]
    values = list(layer_rmsd.values())
    
    colors = ['steelblue' if 'fc2' not in l else 'coral' for l in layers]
    bars = ax.bar(layers, values, color=colors)
    
    ax.set_xlabel('Layer')
    ax.set_ylabel('RMSD from Initialization')
    ax.set_title('Layer-wise Weight Change During Training')
    ax.tick_params(axis='x', rotation=15)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001, 
                f'{val:.4f}', ha='center', fontsize=9)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='coral', label='Branded Layer (fc2)'),
                       Patch(facecolor='steelblue', label='Other Layers')]
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_weight_distribution(branded_weights, baseline_weights, filename):
    """Compare weight distributions between branded and baseline models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1 = axes[0]
    ax1.hist(branded_weights, bins=100, alpha=0.7, color='steelblue', label='Branded')
    ax1.set_xlabel('Weight Value')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Branded Model Weight Distribution (fc2)')
    ax1.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax1.legend()
    
    ax2 = axes[1]
    ax2.hist(baseline_weights, bins=100, alpha=0.7, color='coral', label='Baseline')
    ax2.set_xlabel('Weight Value')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Baseline Model Weight Distribution (fc2)')
    ax2.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_multi_seed_results(results, filename):
    """Plot results from multiple seed experiment with error bars."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    
    # Accuracy comparison with error bars
    ax1 = axes[0]
    branded_mean, branded_std = results['branded_acc']
    baseline_mean, baseline_std = results['baseline_acc']
    
    x = [0, 1]
    means = [branded_mean, baseline_mean]
    stds = [branded_std, baseline_std]
    colors = ['steelblue', 'coral']
    
    bars = ax1.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Branded', 'Baseline'])
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title(f'Accuracy (n={NUM_RUNS} runs)')
    ax1.set_ylim(90, 100)
    
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.3, 
                f'{mean:.2f}±{std:.2f}%', ha='center', fontsize=10)
    
    # Pattern correlation with error bars
    ax2 = axes[1]
    corr_mean, corr_std = results['branded_corr']
    ax2.bar([0], [corr_mean], yerr=[corr_std], capsize=5, color='forestgreen', alpha=0.8)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Detection Threshold')
    ax2.set_xticks([0])
    ax2.set_xticklabels(['Pattern Correlation'])
    ax2.set_ylabel('Correlation')
    ax2.set_title(f'Pattern Preservation (n={NUM_RUNS} runs)')
    ax2.set_ylim(0, 1.1)
    ax2.legend()
    ax2.text(0, corr_mean + corr_std + 0.03, f'{corr_mean:.4f}±{corr_std:.4f}', ha='center', fontsize=10)
    
    # Statistical significance
    ax3 = axes[2]
    p_value = results['p_value']
    significance = "Significant (p<0.05)" if p_value < 0.05 else "Not Significant"
    color = 'green' if p_value >= 0.05 else 'orange'
    
    ax3.text(0.5, 0.6, f"T-test Results", fontsize=14, ha='center', fontweight='bold', 
             transform=ax3.transAxes)
    ax3.text(0.5, 0.45, f"t-statistic: {results['t_stat']:.4f}", fontsize=12, ha='center',
             transform=ax3.transAxes)
    ax3.text(0.5, 0.3, f"p-value: {p_value:.4f}", fontsize=12, ha='center',
             transform=ax3.transAxes)
    ax3.text(0.5, 0.15, significance, fontsize=12, ha='center', color=color, fontweight='bold',
             transform=ax3.transAxes)
    ax3.axis('off')
    ax3.set_title('Statistical Significance Test')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_width_analysis(results, filename):
    """Plot how network width affects branding."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    widths = sorted(results.keys())
    accs = [results[w]['accuracy'] for w in widths]
    corrs = [results[w]['correlation'] for w in widths]
    rmsds = [results[w]['rmsd'] for w in widths]
    
    # Accuracy vs Width
    ax1 = axes[0]
    ax1.plot(widths, accs, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Hidden Layer Width')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Accuracy vs Network Width')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    # Correlation vs Width
    ax2 = axes[1]
    ax2.plot(widths, corrs, 'go-', linewidth=2, markersize=8)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Detection Threshold')
    ax2.set_xlabel('Hidden Layer Width')
    ax2.set_ylabel('Pattern Correlation')
    ax2.set_title('Pattern Preservation vs Width')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    ax2.legend()
    
    # RMSD vs Width
    ax3 = axes[2]
    ax3.plot(widths, rmsds, 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('Hidden Layer Width')
    ax3.set_ylabel('Final RMSD')
    ax3.set_title('Weight Deviation vs Width')
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale('log')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_activation_analysis(results, filename):
    """Plot how different activations affect branding."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    activations = list(results.keys())
    accs = [results[a]['accuracy'] for a in activations]
    corrs = [results[a]['correlation'] for a in activations]
    rmsds = [results[a]['rmsd'] for a in activations]
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(activations)))
    
    # Accuracy
    ax1 = axes[0]
    bars = ax1.bar(activations, accs, color=colors)
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Accuracy by Activation Function')
    ax1.set_ylim(90, 100)
    ax1.tick_params(axis='x', rotation=15)
    
    # Correlation
    ax2 = axes[1]
    bars = ax2.bar(activations, corrs, color=colors)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
    ax2.set_ylabel('Pattern Correlation')
    ax2.set_title('Pattern Preservation by Activation')
    ax2.set_ylim(0, 1.1)
    ax2.tick_params(axis='x', rotation=15)
    
    # RMSD
    ax3 = axes[2]
    bars = ax3.bar(activations, rmsds, color=colors)
    ax3.set_ylabel('Final RMSD')
    ax3.set_title('Weight Deviation by Activation')
    ax3.tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_architecture_comparison(mlp_result, cnn_result, filename):
    """Compare MLP vs CNN branding results."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    archs = ['MLP', 'CNN']
    accs = [mlp_result['accuracy'], cnn_result['accuracy']]
    corrs = [mlp_result['correlation'], cnn_result['correlation']]
    rmsds = [mlp_result['rmsd'], cnn_result['rmsd']]
    
    colors = ['steelblue', 'coral']
    
    # Accuracy
    ax1 = axes[0]
    bars = ax1.bar(archs, accs, color=colors)
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Accuracy: MLP vs CNN')
    ax1.set_ylim(90, 100)
    for bar, val in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
                f'{val:.2f}%', ha='center', fontsize=10)
    
    # Correlation
    ax2 = axes[1]
    bars = ax2.bar(archs, corrs, color=colors)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
    ax2.set_ylabel('Pattern Correlation')
    ax2.set_title('Pattern Preservation: MLP vs CNN')
    ax2.set_ylim(0, 1.1)
    for bar, val in zip(bars, corrs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.4f}', ha='center', fontsize=10)
    
    # RMSD
    ax3 = axes[2]
    bars = ax3.bar(archs, rmsds, color=colors)
    ax3.set_ylabel('Final RMSD')
    ax3.set_title('Weight Deviation: MLP vs CNN')
    for bar, val in zip(bars, rmsds):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002, 
                f'{val:.4f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_optimizer_comparison(results, filename):
    """Plot comparison of different optimizers on pattern preservation."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    optimizers = list(results.keys())
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    # Accuracy comparison
    ax1 = axes[0]
    accs = [results[opt]['accuracy'] for opt in optimizers]
    bars = ax1.bar(optimizers, accs, color=colors)
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Final Accuracy by Optimizer')
    ax1.set_ylim(95, 100)
    for bar, val in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{val:.2f}%', ha='center', fontsize=10)
    
    # Correlation comparison
    ax2 = axes[1]
    corrs = [results[opt]['correlation'] for opt in optimizers]
    bars = ax2.bar(optimizers, corrs, color=colors)
    ax2.set_ylabel('Pattern Correlation')
    ax2.set_title('Pattern Preservation by Optimizer')
    ax2.set_ylim(0, 1.1)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
    for bar, val in zip(bars, corrs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.4f}', ha='center', fontsize=10)
    
    # RMSD comparison
    ax3 = axes[2]
    rmsds = [results[opt]['rmsd'] for opt in optimizers]
    bars = ax3.bar(optimizers, rmsds, color=colors)
    ax3.set_ylabel('Final RMSD')
    ax3.set_title('Weight Deviation by Optimizer')
    for bar, val in zip(bars, rmsds):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0002, 
                f'{val:.4f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_learning_rate_sensitivity(results, filename):
    """Plot how learning rate affects pattern preservation."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    lrs = sorted(results.keys())
    
    # Accuracy vs LR
    ax1 = axes[0]
    accs = [results[lr]['accuracy'] for lr in lrs]
    ax1.semilogx(lrs, accs, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Learning Rate')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Accuracy vs Learning Rate')
    ax1.grid(True, alpha=0.3)
    
    # Correlation vs LR
    ax2 = axes[1]
    corrs = [results[lr]['correlation'] for lr in lrs]
    ax2.semilogx(lrs, corrs, 'go-', linewidth=2, markersize=8)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Detection Threshold')
    ax2.set_xlabel('Learning Rate')
    ax2.set_ylabel('Pattern Correlation')
    ax2.set_title('Pattern Preservation vs Learning Rate')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # RMSD vs LR
    ax3 = axes[2]
    rmsds = [results[lr]['rmsd'] for lr in lrs]
    ax3.semilogx(lrs, rmsds, 'ro-', linewidth=2, markersize=8)
    ax3.set_xlabel('Learning Rate')
    ax3.set_ylabel('Final RMSD')
    ax3.set_title('Weight Deviation vs Learning Rate')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_pattern_scale_ablation(results, filename):
    """Plot ablation study on pattern scale."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    scales = sorted(results.keys())
    
    # Accuracy vs Scale
    ax1 = axes[0]
    accs = [results[s]['accuracy'] for s in scales]
    ax1.plot(scales, accs, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Pattern Scale')
    ax1.set_ylabel('Test Accuracy (%)')
    ax1.set_title('Accuracy vs Pattern Scale')
    ax1.grid(True, alpha=0.3)
    
    # Correlation vs Scale
    ax2 = axes[1]
    corrs = [results[s]['correlation'] for s in scales]
    ax2.plot(scales, corrs, 'go-', linewidth=2, markersize=8)
    ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Detection Threshold')
    ax2.set_xlabel('Pattern Scale')
    ax2.set_ylabel('Pattern Correlation')
    ax2.set_title('Pattern Preservation vs Scale')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Initial pattern visibility
    ax3 = axes[2]
    # Show trade-off between visibility and preservation
    ax3.scatter(scales, corrs, c=accs, cmap='RdYlGn', s=200, edgecolors='black')
    ax3.set_xlabel('Pattern Scale')
    ax3.set_ylabel('Final Correlation')
    ax3.set_title('Scale vs Preservation Trade-off')
    cbar = plt.colorbar(ax3.collections[0], ax=ax3)
    cbar.set_label('Accuracy (%)')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_correlation_over_time(metrics, filename):
    """Plot detailed correlation analysis over training."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    epochs = range(1, len(metrics['pattern_correlation']) + 1)
    correlations = metrics['pattern_correlation']
    
    # Correlation over time
    ax1 = axes[0, 0]
    ax1.plot(epochs, correlations, 'g-', linewidth=2, label='Pearson Correlation')
    if 'cosine_similarity' in metrics:
        ax1.plot(epochs, metrics['cosine_similarity'], 'b--', linewidth=2, label='Cosine Similarity')
    ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Detection Threshold')
    ax1.axhline(y=0.9, color='orange', linestyle=':', alpha=0.5, label='90% Preservation')
    ax1.fill_between(epochs, 0.5, correlations, alpha=0.2, color='green')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Correlation')
    ax1.set_title('Pattern Correlation Over Training')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)
    
    # Correlation decay rate
    ax2 = axes[0, 1]
    decay_rate = -np.gradient(correlations)
    ax2.plot(epochs, decay_rate, 'r-', linewidth=2)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Decay Rate (per epoch)')
    ax2.set_title('Pattern Decay Rate')
    ax2.grid(True, alpha=0.3)
    
    # Log-scale correlation (for half-life estimation)
    ax3 = axes[1, 0]
    log_corr = np.log(np.array(correlations))
    ax3.plot(epochs, log_corr, 'g-', linewidth=2)
    # Fit linear regression for decay constant
    slope, intercept, r_value, _, _ = stats.linregress(list(epochs), log_corr)
    fit_line = slope * np.array(list(epochs)) + intercept
    ax3.plot(epochs, fit_line, 'r--', linewidth=2, 
             label=f'Fit: λ={-slope:.6f}/epoch, R²={r_value**2:.4f}')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('ln(Correlation)')
    ax3.set_title('Exponential Decay Analysis')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Projected future correlation
    ax4 = axes[1, 1]
    future_epochs = np.arange(1, 500)
    projected_corr = np.exp(intercept) * np.exp(slope * future_epochs)
    ax4.plot(future_epochs, projected_corr, 'b-', linewidth=2)
    ax4.axhline(y=0.5, color='red', linestyle='--', label='Detection Threshold')
    ax4.axhline(y=0.9, color='orange', linestyle=':', label='90% Preservation')
    # Find when correlation hits 0.5
    half_life_epoch = (np.log(0.5) - intercept) / slope if slope < 0 else float('inf')
    if half_life_epoch > 0 and half_life_epoch < 500:
        ax4.axvline(x=half_life_epoch, color='purple', linestyle='--', 
                    label=f'Half-life: {half_life_epoch:.0f} epochs')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Projected Correlation')
    ax4.set_title('Pattern Persistence Projection')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
    return -slope, half_life_epoch  # Return decay constant and half-life

def plot_comprehensive_summary(all_results, filename):
    """Create a comprehensive summary figure for the report."""
    fig = plt.figure(figsize=(16, 12))
    
    # Create grid
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # Pattern before/after
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(all_results['pattern_initial'].reshape(36, 40), cmap='RdBu_r')
    ax1.set_title('Initial Pattern', fontsize=10)
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(all_results['pattern_final'].reshape(36, 40), cmap='RdBu_r')
    ax2.set_title('After 50 Epochs', fontsize=10)
    ax2.axis('off')
    
    # Metrics summary
    ax3 = fig.add_subplot(gs[0, 2:])
    metrics_text = f"""
    EXPERIMENT SUMMARY
    ══════════════════════════════
    
    Branded Model Accuracy:    {all_results['branded_acc']:.2f}%
    Baseline Model Accuracy:   {all_results['baseline_acc']:.2f}%
    Performance Difference:    {all_results['branded_acc'] - all_results['baseline_acc']:+.2f}%
    
    Pattern Correlation:       {all_results['correlation']:.4f}
    Cosine Similarity:         {all_results.get('cosine_sim', 'N/A')}
    Pattern Decay Rate:        {all_results['decay_rate']:.6f}/epoch
    Estimated Half-life:       {all_results['half_life']:.0f} epochs
    
    Final RMSD:               {all_results['rmsd']:.6f}
    """
    ax3.text(0.1, 0.5, metrics_text, transform=ax3.transAxes, fontsize=11,
             verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax3.axis('off')
    
    # Training curves
    ax4 = fig.add_subplot(gs[1, :2])
    epochs = range(1, len(all_results['train_loss']) + 1)
    ax4.plot(epochs, all_results['test_acc'], 'b-', label='Branded', linewidth=2)
    ax4.plot(epochs, all_results['baseline_test_acc'], 'r--', label='Baseline', linewidth=2)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Test Accuracy (%)')
    ax4.set_title('Training Progress')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Correlation evolution
    ax5 = fig.add_subplot(gs[1, 2:])
    ax5.plot(epochs, all_results['pattern_correlation'], 'g-', linewidth=2)
    ax5.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
    ax5.fill_between(epochs, 0.5, all_results['pattern_correlation'], alpha=0.2, color='green')
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Correlation')
    ax5.set_title('Pattern Preservation')
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim(0, 1.05)
    
    # Robustness analysis
    ax6 = fig.add_subplot(gs[2, :2])
    if 'robustness' in all_results:
        noise_levels = list(all_results['robustness'].keys())
        corrs = list(all_results['robustness'].values())
        colors = ['green' if c > 0.5 else 'red' for c in corrs]
        bars = ax6.bar([f'{n*100:.0f}%' for n in noise_levels], corrs, color=colors)
        ax6.axhline(y=0.5, color='red', linestyle='--')
        ax6.set_xlabel('Noise Level')
        ax6.set_ylabel('Correlation')
        ax6.set_title('Robustness Under Perturbation')
        ax6.set_ylim(0, 1.1)
    
    # Layer-wise RMSD
    ax7 = fig.add_subplot(gs[2, 2:])
    if 'layer_rmsd' in all_results:
        layers = [k.replace('.weight', '') for k in all_results['layer_rmsd'].keys()]
        values = list(all_results['layer_rmsd'].values())
        colors = ['coral' if 'fc2' in l else 'steelblue' for l in layers]
        ax7.bar(layers, values, color=colors)
        ax7.set_xlabel('Layer')
        ax7.set_ylabel('RMSD')
        ax7.set_title('Layer-wise Weight Change')
        ax7.tick_params(axis='x', rotation=15)
    
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()

# ============================================================================
# TRAINING FUNCTION
# ============================================================================
def train_model(model, trainloader, testloader, criterion, optimizer, 
                epochs, device, initial_state=None, pattern=None, 
                is_branded=True, checkpoint_epochs=None, h_vis=36, w_vis=40):
    """
    Train model and track comprehensive metrics.
    """
    metrics = {
        'train_loss': [],
        'test_acc': [],
        'rmsd': [],
        'pattern_correlation': [],
        'cosine_similarity': [],
        'ssim': [],
        'pattern_snr': [],
        'gradient_magnitudes': []
    }
    weight_history = []
    
    if checkpoint_epochs is None:
        checkpoint_epochs = [0, 1, 5, 10, 25, epochs]
    
    model.to(device)
    model.train()
    
    # Save initial state if not provided
    if initial_state is None:
        initial_state = copy.deepcopy(model.state_dict())
    
    # Record initial weights
    if is_branded and 0 in checkpoint_epochs:
        with torch.no_grad():
            w = model.fc2.weight.data[0, :].cpu().numpy()
            weight_history.append((0, w.copy()))
    
    for epoch in range(epochs):
        running_loss = 0.0
        epoch_grad_mags = []
        
        for i, data in enumerate(trainloader):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Track gradient magnitudes
            if i == 0:  # Sample first batch per epoch
                grad_mag = track_gradient_magnitude(model)
                epoch_grad_mags.append(grad_mag)
            
            optimizer.step()
            running_loss += loss.item()
        
        # Calculate metrics
        avg_loss = running_loss / len(trainloader)
        test_acc = evaluate_accuracy(model, testloader, device)
        rmsd = calculate_rmsd(model, initial_state)
        
        metrics['train_loss'].append(avg_loss)
        metrics['test_acc'].append(test_acc)
        metrics['rmsd'].append(rmsd)
        
        if epoch_grad_mags:
            metrics['gradient_magnitudes'].append(epoch_grad_mags[0])
        
        if is_branded and pattern is not None:
            corr, _ = calculate_pattern_correlation(model, pattern)
            snr = calculate_pattern_snr(model, pattern)
            cos_sim = calculate_cosine_similarity(model, pattern)
            
            # Calculate SSIM
            with torch.no_grad():
                current_w = model.fc2.weight.data[0, :].cpu().numpy()
                ssim_val = calculate_ssim(current_w, pattern, h_vis, w_vis)
            
            metrics['pattern_correlation'].append(corr)
            metrics['pattern_snr'].append(snr)
            metrics['cosine_similarity'].append(cos_sim)
            metrics['ssim'].append(ssim_val)
            
            # Save weight snapshot at checkpoints
            if (epoch + 1) in checkpoint_epochs:
                with torch.no_grad():
                    w = model.fc2.weight.data[0, :].cpu().numpy()
                    weight_history.append((epoch + 1, w.copy()))
        
        # Progress output
        if is_branded:
            corr_str = f" | Corr: {metrics['pattern_correlation'][-1]:.4f}" if pattern is not None else ""
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | "
                  f"Test Acc: {test_acc:.2f}% | RMSD: {rmsd:.6f}{corr_str}")
        else:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | "
                  f"Test Acc: {test_acc:.2f}% | RMSD: {rmsd:.6f}")
    
    return metrics, weight_history, initial_state

# ============================================================================
# MAIN EXPERIMENT
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("EXPERIMENT: Neural Network Branding")
    print("=" * 60)
    
    start_time = time.time()
    
    # Create the pattern
    print("\n[1] Creating Duck Pattern for Branding...")
    pattern_flat, h_vis, w_vis = create_duck_pattern()
    print(f"    Pattern shape: {h_vis}x{w_vis} = {len(pattern_flat)} weights")
    
    # Save original pattern visualization
    visualize_weights(pattern_flat, h_vis, w_vis, 
                     "Original Duck Pattern (Target)", 
                     "pattern_original.png")
    print("    Saved: pattern_original.png")
    
    # ========================================================================
    # BRANDED MODEL
    # ========================================================================
    print("\n[2] Training BRANDED Model...")
    print("-" * 40)
    
    branded_model = BrandedMLP(hidden_size=HIDDEN_SIZE)
    
    # Initialize and embed pattern
    with torch.no_grad():
        nn.init.xavier_uniform_(branded_model.fc2.weight)
        pattern_tensor = torch.tensor(pattern_flat, dtype=torch.float32) * PATTERN_SCALE
        branded_model.fc2.weight.data[0, :] = pattern_tensor
    
    # Save initial state
    branded_initial_state = copy.deepcopy(branded_model.state_dict())
    
    # Visualize initial branded weights
    with torch.no_grad():
        initial_weights = branded_model.fc2.weight.data[0, :].cpu().numpy()
    visualize_weights(initial_weights, h_vis, w_vis,
                     "Branded Weights (Before Training)",
                     "branded_weights_initial.png")
    print("    Saved: branded_weights_initial.png")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(branded_model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    
    # Checkpoint epochs for visualization
    checkpoints = [0, 1, 2, 5, 10, 20, 30, 40, EPOCHS]
    
    # Train branded model
    branded_metrics, weight_history, _ = train_model(
        branded_model, trainloader, testloader, criterion, optimizer,
        EPOCHS, DEVICE, branded_initial_state, pattern_flat,
        is_branded=True, checkpoint_epochs=checkpoints
    )
    
    # Visualize final branded weights
    with torch.no_grad():
        final_weights = branded_model.fc2.weight.data[0, :].cpu().numpy()
    visualize_weights(final_weights, h_vis, w_vis,
                     f"Branded Weights (After {EPOCHS} Epochs)",
                     "branded_weights_final.png")
    print("    Saved: branded_weights_final.png")
    
    # Create pattern evolution visualization
    visualize_pattern_evolution(weight_history, h_vis, w_vis, "pattern_evolution.png")
    print("    Saved: pattern_evolution.png")
    
    # ========================================================================
    # BASELINE MODEL (No Branding)
    # ========================================================================
    print("\n[3] Training BASELINE Model (No Branding)...")
    print("-" * 40)
    
    baseline_model = BrandedMLP(hidden_size=HIDDEN_SIZE)
    
    # Standard initialization (no pattern)
    with torch.no_grad():
        nn.init.xavier_uniform_(baseline_model.fc2.weight)
    
    baseline_initial_state = copy.deepcopy(baseline_model.state_dict())
    
    # Same training setup
    optimizer_baseline = optim.SGD(baseline_model.parameters(), lr=LEARNING_RATE, momentum=0.9)
    
    # Train baseline model
    baseline_metrics, _, _ = train_model(
        baseline_model, trainloader, testloader, criterion, optimizer_baseline,
        EPOCHS, DEVICE, baseline_initial_state, None,
        is_branded=False
    )
    
    # ========================================================================
    # ANALYSIS AND VISUALIZATION
    # ========================================================================
    print("\n[4] Generating Analysis and Visualizations...")
    print("-" * 40)
    
    # Combine metrics for plotting
    combined_metrics = {
        'train_loss': branded_metrics['train_loss'],
        'test_acc': branded_metrics['test_acc'],
        'rmsd': branded_metrics['rmsd'],
        'pattern_correlation': branded_metrics['pattern_correlation'],
        'baseline_train_loss': baseline_metrics['train_loss'],
        'baseline_test_acc': baseline_metrics['test_acc'],
        'baseline_rmsd': baseline_metrics['rmsd']
    }
    
    plot_training_metrics(combined_metrics, "training_metrics.png")
    print("    Saved: training_metrics.png")
    
    # Final comparison
    final_branded_acc = branded_metrics['test_acc'][-1]
    final_baseline_acc = baseline_metrics['test_acc'][-1]
    final_correlation = branded_metrics['pattern_correlation'][-1]
    
    plot_final_comparison(final_branded_acc, final_baseline_acc, 
                         final_correlation, "final_comparison.png")
    print("    Saved: final_comparison.png")
    
    # ========================================================================
    # EXTENDED ANALYSIS
    # ========================================================================
    print("\n[5] Running Extended Analysis...")
    print("-" * 40)
    
    # Robustness Analysis - Test pattern under noise
    print("    Testing pattern robustness under perturbation...")
    robustness_results = test_pattern_robustness(
        branded_model, pattern_flat, 
        noise_levels=[0.01, 0.02, 0.05, 0.1, 0.2]
    )
    plot_robustness_analysis(robustness_results, "robustness_analysis.png")
    print("    Saved: robustness_analysis.png")
    
    # Layer-wise RMSD Analysis
    print("    Computing layer-wise weight changes...")
    layer_rmsd = compute_layer_wise_rmsd(branded_model, branded_initial_state)
    plot_layer_wise_rmsd(layer_rmsd, "layer_wise_rmsd.png")
    print("    Saved: layer_wise_rmsd.png")
    
    # Weight Distribution Comparison
    print("    Comparing weight distributions...")
    branded_weights_dist = compute_weight_histogram(branded_model)
    baseline_weights_dist = compute_weight_histogram(baseline_model)
    plot_weight_distribution(branded_weights_dist, baseline_weights_dist, 
                            "weight_distribution.png")
    print("    Saved: weight_distribution.png")
    
    # Detailed Correlation Analysis
    print("    Analyzing correlation dynamics...")
    decay_constant, half_life = plot_correlation_over_time(branded_metrics, "correlation_analysis.png")
    print("    Saved: correlation_analysis.png")
    
    # Get final cosine similarity and SSIM if available
    final_cosine = branded_metrics['cosine_similarity'][-1] if branded_metrics['cosine_similarity'] else None
    final_ssim = branded_metrics['ssim'][-1] if branded_metrics['ssim'] else None
    
    # ========================================================================
    # EXTENDED EXPERIMENTS - Addressing Report Limitations
    # ========================================================================
    run_extended_experiments = True  # Set to True to address limitations
    run_ablations = False  # Set to True to run full ablation studies
    
    multi_seed_results = None
    width_results = None
    activation_results = None
    cnn_results = None
    
    if run_extended_experiments:
        print("\n[6] Running Extended Experiments (Addressing Limitations)...")
        print("-" * 40)
        
        # 6a. Multiple Seeds for Statistical Significance
        print("\n  [6a] Multi-Seed Experiment (Statistical Significance)...")
        print("       Running 5 seeds for confidence intervals...")
        multi_seed_results = run_multiple_seeds_experiment(
            5, trainloader, testloader, DEVICE
        )
        plot_multi_seed_results(multi_seed_results, "multi_seed_results.png")
        print("       Saved: multi_seed_results.png")
        
        # Statistical summary
        final_corrs = multi_seed_results['raw_branded']['correlation']
        mean_corr = multi_seed_results['branded_corr'][0]
        std_corr = multi_seed_results['branded_corr'][1]
        print(f"       Final Correlation: {mean_corr:.4f} ± {std_corr:.4f} (n=5)")
        print(f"       T-test p-value: {multi_seed_results['p_value']:.4f}")
        
        # 6b. Network Width Analysis (Phase Transition Study)
        print("\n  [6b] Width Analysis (Phase Transition Study)...")
        width_results = run_width_analysis(
            [256, 512, 1024, 1440, 2048], trainloader, testloader, DEVICE, epochs=20
        )
        plot_width_analysis(width_results, "width_analysis.png")
        print("       Saved: width_analysis.png")
        
        # 6c. Activation Function Comparison
        print("\n  [6c] Activation Function Analysis...")
        activation_results = run_activation_analysis(
            ['relu', 'tanh', 'leaky_relu', 'gelu'],
            trainloader, testloader, DEVICE, epochs=20
        )
        plot_activation_analysis(activation_results, "activation_analysis.png")
        print("       Saved: activation_analysis.png")
        
        # 6d. CNN Architecture Experiment
        print("\n  [6d] CNN Architecture Experiment...")
        cnn_results = run_cnn_experiment(trainloader, testloader, DEVICE, epochs=20)
        print(f"       CNN Final Accuracy: {cnn_results['accuracy']:.2f}%")
        print(f"       CNN Final Correlation: {cnn_results['correlation']:.4f}")
        
        # Create MLP result dict for comparison
        mlp_result = {
            'accuracy': final_branded_acc,
            'correlation': final_correlation,
            'rmsd': branded_metrics['rmsd'][-1]
        }
        
        # Architecture comparison plot
        plot_architecture_comparison(mlp_result, cnn_results, "architecture_comparison.png")
        print("       Saved: architecture_comparison.png")
    
    optimizer_results = {}
    lr_results = {}
    scale_results = {}
    
    if run_ablations:
        print("\n[7] Running Ablation Studies...")
        print("-" * 40)
        
        # Optimizer Comparison
        print("    Comparing optimizers...")
        for opt_name in OPTIMIZERS_TO_TEST:
            print(f"      Testing {opt_name}...")
            model = BrandedMLP(hidden_size=HIDDEN_SIZE)
            with torch.no_grad():
                nn.init.xavier_uniform_(model.fc2.weight)
                model.fc2.weight.data[0, :] = torch.tensor(pattern_flat, dtype=torch.float32) * PATTERN_SCALE
            
            init_state = copy.deepcopy(model.state_dict())
            opt = get_optimizer(model, opt_name, LEARNING_RATE)
            
            metrics, _, _ = train_model(
                model, trainloader, testloader, criterion, opt,
                20, DEVICE, init_state, pattern_flat,
                is_branded=True, checkpoint_epochs=[], h_vis=h_vis, w_vis=w_vis
            )
            
            optimizer_results[opt_name] = {
                'accuracy': metrics['test_acc'][-1],
                'correlation': metrics['pattern_correlation'][-1],
                'rmsd': metrics['rmsd'][-1]
            }
        
        plot_optimizer_comparison(optimizer_results, "optimizer_comparison.png")
        print("    Saved: optimizer_comparison.png")
        
        # Learning Rate Sensitivity
        print("    Testing learning rate sensitivity...")
        for lr in LEARNING_RATES_TO_TEST:
            print(f"      Testing LR={lr}...")
            model = BrandedMLP(hidden_size=HIDDEN_SIZE)
            with torch.no_grad():
                nn.init.xavier_uniform_(model.fc2.weight)
                model.fc2.weight.data[0, :] = torch.tensor(pattern_flat, dtype=torch.float32) * PATTERN_SCALE
            
            init_state = copy.deepcopy(model.state_dict())
            opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            
            metrics, _, _ = train_model(
                model, trainloader, testloader, criterion, opt,
                20, DEVICE, init_state, pattern_flat,
                is_branded=True, checkpoint_epochs=[], h_vis=h_vis, w_vis=w_vis
            )
            
            lr_results[lr] = {
                'accuracy': metrics['test_acc'][-1],
                'correlation': metrics['pattern_correlation'][-1],
                'rmsd': metrics['rmsd'][-1]
            }
        
        plot_learning_rate_sensitivity(lr_results, "lr_sensitivity.png")
        print("    Saved: lr_sensitivity.png")
        
        # Pattern Scale Ablation
        print("    Testing pattern scale sensitivity...")
        for scale in PATTERN_SCALES_TO_TEST:
            print(f"      Testing scale={scale}...")
            model = BrandedMLP(hidden_size=HIDDEN_SIZE)
            with torch.no_grad():
                nn.init.xavier_uniform_(model.fc2.weight)
                model.fc2.weight.data[0, :] = torch.tensor(pattern_flat, dtype=torch.float32) * scale
            
            init_state = copy.deepcopy(model.state_dict())
            opt = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
            
            metrics, _, _ = train_model(
                model, trainloader, testloader, criterion, opt,
                20, DEVICE, init_state, pattern_flat * scale,
                is_branded=True, checkpoint_epochs=[], h_vis=h_vis, w_vis=w_vis
            )
            
            scale_results[scale] = {
                'accuracy': metrics['test_acc'][-1],
                'correlation': metrics['pattern_correlation'][-1],
                'rmsd': metrics['rmsd'][-1]
            }
        
        plot_pattern_scale_ablation(scale_results, "scale_ablation.png")
        print("    Saved: scale_ablation.png")
    
    # ========================================================================
    # COMPREHENSIVE SUMMARY FIGURE
    # ========================================================================
    print("\n[7] Creating Comprehensive Summary...")
    print("-" * 40)
    
    # Collect all results for summary
    with torch.no_grad():
        pattern_initial = branded_initial_state['fc2.weight'][0, :].cpu().numpy()
        pattern_final = branded_model.fc2.weight.data[0, :].cpu().numpy()
    
    all_results = {
        'branded_acc': final_branded_acc,
        'baseline_acc': final_baseline_acc,
        'correlation': final_correlation,
        'cosine_sim': f"{final_cosine:.4f}" if final_cosine else "N/A",
        'ssim': f"{final_ssim:.4f}" if final_ssim else "N/A",
        'decay_rate': decay_constant,
        'half_life': half_life,
        'rmsd': branded_metrics['rmsd'][-1],
        'train_loss': branded_metrics['train_loss'],
        'test_acc': branded_metrics['test_acc'],
        'baseline_test_acc': baseline_metrics['test_acc'],
        'pattern_correlation': branded_metrics['pattern_correlation'],
        'robustness': robustness_results,
        'layer_rmsd': layer_rmsd,
        'pattern_initial': pattern_initial,
        'pattern_final': pattern_final
    }
    
    plot_comprehensive_summary(all_results, "comprehensive_summary.png")
    print("    Saved: comprehensive_summary.png")
    
    # ========================================================================
    # RESULTS SUMMARY
    # ========================================================================
    elapsed_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)
    print(f"\nTraining Configuration:")
    print(f"  - Epochs: {EPOCHS}")
    print(f"  - Batch Size: {BATCH_SIZE}")
    print(f"  - Learning Rate: {LEARNING_RATE}")
    print(f"  - Hidden Size: {HIDDEN_SIZE}")
    print(f"  - Device: {DEVICE}")
    
    print(f"\nFinal Performance:")
    print(f"  - Branded Model Accuracy:  {final_branded_acc:.2f}%")
    print(f"  - Baseline Model Accuracy: {final_baseline_acc:.2f}%")
    print(f"  - Performance Difference:  {final_branded_acc - final_baseline_acc:+.2f}%")
    
    print(f"\nPattern Preservation:")
    print(f"  - Initial Correlation:  1.0000 (by definition)")
    print(f"  - Final Correlation:    {final_correlation:.4f}")
    if final_cosine:
        print(f"  - Final Cosine Sim:     {final_cosine:.4f}")
    if final_ssim:
        print(f"  - Final SSIM:           {final_ssim:.4f}")
    print(f"  - Decay Constant (λ):   {decay_constant:.6f} per epoch")
    print(f"  - Estimated Half-life:  {half_life:.0f} epochs")
    print(f"  - Pattern Survived:     {'YES' if final_correlation > 0.5 else 'PARTIALLY' if final_correlation > 0.2 else 'NO'}")
    
    print(f"\nRobustness Analysis:")
    for noise, corr in robustness_results.items():
        status = "✓ Detectable" if corr > 0.5 else "✗ Degraded"
        print(f"  - Noise {noise*100:5.1f}%: Correlation = {corr:.4f} {status}")
    
    print(f"\nWeight Statistics:")
    print(f"  - Branded RMSD:  {branded_metrics['rmsd'][-1]:.6f}")
    print(f"  - Baseline RMSD: {baseline_metrics['rmsd'][-1]:.6f}")
    print(f"\n  Layer-wise RMSD:")
    for layer, rmsd in layer_rmsd.items():
        print(f"    - {layer}: {rmsd:.6f}")
    
    # Print extended experiment results if available
    if run_extended_experiments:
        print(f"\n--- Extended Experiments Results ---")
        
        if multi_seed_results:
            corr_mean, corr_std = multi_seed_results['branded_corr']
            acc_mean, acc_std = multi_seed_results['branded_acc']
            n_runs = len(multi_seed_results['raw_branded']['correlation'])
            print(f"\nMulti-Seed Analysis (n={n_runs}):")
            print(f"  - Final Correlation: {corr_mean:.4f} ± {corr_std:.4f}")
            print(f"  - Final Accuracy:    {acc_mean:.2f}% ± {acc_std:.2f}%")
            print(f"  - T-test p-value:    {multi_seed_results['p_value']:.4f}")
        
        if width_results:
            print(f"\nWidth Analysis (Phase Transition):")
            for width, res in width_results.items():
                print(f"  - Width {width}: Corr={res['correlation']:.4f}, Acc={res['accuracy']:.2f}%")
        
        if activation_results:
            print(f"\nActivation Function Comparison:")
            for act, res in activation_results.items():
                print(f"  - {act.upper()}: Corr={res['correlation']:.4f}, Acc={res['accuracy']:.2f}%")
        
        if cnn_results:
            print(f"\nCNN Architecture:")
            print(f"  - Final Accuracy:    {cnn_results['accuracy']:.2f}%")
            print(f"  - Final Correlation: {cnn_results['correlation']:.4f}")
    
    print(f"\nExecution Time: {elapsed_time/60:.2f} minutes")
    
    print("\n" + "=" * 60)
    print("Generated Files:")
    print("=" * 60)
    print("  1.  pattern_original.png        - Original duck pattern")
    print("  2.  branded_weights_initial.png - Weights before training")
    print("  3.  branded_weights_final.png   - Weights after training")
    print("  4.  pattern_evolution.png       - Pattern evolution over epochs")
    print("  5.  training_metrics.png        - Training curves comparison")
    print("  6.  final_comparison.png        - Summary comparison")
    print("  7.  robustness_analysis.png     - Pattern robustness under noise")
    print("  8.  layer_wise_rmsd.png         - Layer-by-layer weight changes")
    print("  9.  weight_distribution.png     - Weight distribution comparison")
    print("  10. correlation_analysis.png    - Detailed correlation dynamics")
    print("  11. comprehensive_summary.png   - Full experiment summary")
    if run_extended_experiments:
        print("  12. multi_seed_results.png      - Multi-run statistical analysis")
        print("  13. width_analysis.png          - Network width phase transition")
        print("  14. activation_analysis.png     - Activation function comparison")
        print("  15. architecture_comparison.png - MLP vs CNN comparison")
    if run_ablations:
        print("  16. optimizer_comparison.png    - Optimizer comparison")
        print("  17. lr_sensitivity.png          - Learning rate sensitivity")
        print("  18. scale_ablation.png          - Pattern scale ablation")
    
    # Save numerical results to file (extended)
    with open("experiment_results.txt", "w") as f:
        f.write("Neural Network Branding - Experiment Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Epochs: {EPOCHS}\n")
        f.write(f"  Batch Size: {BATCH_SIZE}\n")
        f.write(f"  Learning Rate: {LEARNING_RATE}\n")
        f.write(f"  Hidden Size: {HIDDEN_SIZE}\n")
        f.write(f"  Pattern Scale: {PATTERN_SCALE}\n\n")
        
        f.write(f"Final Results:\n")
        f.write(f"  Branded Model Accuracy: {final_branded_acc:.2f}%\n")
        f.write(f"  Baseline Model Accuracy: {final_baseline_acc:.2f}%\n")
        f.write(f"  Performance Difference: {final_branded_acc - final_baseline_acc:+.2f}%\n\n")
        
        f.write(f"Pattern Preservation Metrics:\n")
        f.write(f"  Pearson Correlation: {final_correlation:.4f}\n")
        if final_cosine:
            f.write(f"  Cosine Similarity: {final_cosine:.4f}\n")
        if final_ssim:
            f.write(f"  SSIM: {final_ssim:.4f}\n")
        f.write(f"\n")
        
        f.write(f"Pattern Dynamics:\n")
        f.write(f"  Decay Constant (λ): {decay_constant:.6f} per epoch\n")
        f.write(f"  Estimated Half-life: {half_life:.0f} epochs\n")
        f.write(f"  Time to 90% preservation: {(np.log(0.9) / -decay_constant):.0f} epochs\n")
        f.write(f"  Time to 50% preservation: {half_life:.0f} epochs\n\n")
        
        f.write(f"Robustness Analysis:\n")
        for noise, corr in robustness_results.items():
            status = "Detectable" if corr > 0.5 else "Degraded"
            f.write(f"  Noise {noise*100:.1f}%: {corr:.4f} ({status})\n")
        
        f.write(f"\nLayer-wise RMSD:\n")
        for layer, rmsd in layer_rmsd.items():
            f.write(f"  {layer}: {rmsd:.6f}\n")
        
        # Extended experiments results
        if run_extended_experiments:
            f.write(f"\n" + "=" * 60 + "\n")
            f.write(f"EXTENDED EXPERIMENTS (Addressing Limitations)\n")
            f.write(f"=" * 60 + "\n\n")
            
            if multi_seed_results:
                corr_mean, corr_std = multi_seed_results['branded_corr']
                acc_mean, acc_std = multi_seed_results['branded_acc']
                raw_corrs = multi_seed_results['raw_branded']['correlation']
                raw_accs = multi_seed_results['raw_branded']['accuracy']
                n_runs = len(raw_corrs)
                f.write(f"Multi-Seed Analysis (n={n_runs}):\n")
                f.write(f"  Mean Final Correlation: {corr_mean:.4f}\n")
                f.write(f"  Std Final Correlation: {corr_std:.4f}\n")
                f.write(f"  Mean Final Accuracy: {acc_mean:.2f}%\n")
                f.write(f"  Std Final Accuracy: {acc_std:.2f}%\n")
                f.write(f"  T-test p-value: {multi_seed_results['p_value']:.4f}\n")
                f.write(f"  Individual Seeds:\n")
                for i, (c, a) in enumerate(zip(raw_corrs, raw_accs)):
                    f.write(f"    Seed {i}: Corr={c:.4f}, Acc={a:.2f}%\n")
                f.write(f"\n")
            
            if width_results:
                f.write(f"Network Width Analysis:\n")
                for width, res in width_results.items():
                    f.write(f"  Width {width}: Corr={res['correlation']:.4f}, Acc={res['accuracy']:.2f}%\n")
                f.write(f"\n")
            
            if activation_results:
                f.write(f"Activation Function Comparison:\n")
                for act, res in activation_results.items():
                    f.write(f"  {act.upper()}: Corr={res['correlation']:.4f}, Acc={res['accuracy']:.2f}%\n")
                f.write(f"\n")
            
            if cnn_results:
                f.write(f"CNN Architecture Results:\n")
                f.write(f"  Final Accuracy: {cnn_results['accuracy']:.2f}%\n")
                f.write(f"  Final Correlation: {cnn_results['correlation']:.4f}\n")
                f.write(f"\n")
        
        f.write(f"\nCorrelation History (per 10 epochs):\n")
        for i, corr in enumerate(branded_metrics['pattern_correlation']):
            if (i + 1) % 10 == 0 or i == 0:
                f.write(f"  Epoch {i+1}: {corr:.4f}\n")
        
        f.write(f"\nExecution Time: {elapsed_time/60:.2f} minutes\n")
    print("  19. experiment_results.txt      - Full numerical results")
    
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60 + "\n")
    
    return all_results

if __name__ == "__main__":
    results = main()