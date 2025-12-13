import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os
from data_loader import load_data, TextDataset
from models import LinearModel, MLPModel, AttentionModel, TransformerModel
from utils import estimate_flops, generate_text

BATCH_SIZE = 64
EPOCHS = 5
LR = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_one_run(model_class, dataset_data, hyperparams, run_name):
    vocab, text = dataset_data
    context_len = hyperparams.get('context_len', 32)

    dataset = TextDataset(text, context_len, vocab)

    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)
    
    model = model_class(len(vocab), **hyperparams).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    total_flops = 0
    flops_per_step = estimate_flops(model, context_len)
 
    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y[:, -1])
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            total_flops += flops_per_step * BATCH_SIZE
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"  [{run_name}] Epoch {epoch+1} Loss: {avg_loss:.4f}")

    model.eval()
    total_ll = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y[:, -1])
            total_ll -= loss.item()
    
    avg_test_ll = total_ll / len(test_loader)
    
    return {
        'model': model,
        'train_losses': train_losses,
        'final_test_ll': avg_test_ll,
        'total_flops': total_flops,
        'hyperparams': hyperparams
    }

def run_deliverable_1():
    print("Starting Character-Level Tasks")

    vocab, text = load_data('tiny_shakespeare', 'char')
    dataset_data = (vocab, text)

    experiments = {
        'Linear': {
            'class': LinearModel,
            'fixed': {'embed_dim': 64},
            'sweep_key': 'context_len',
            'sweep_values': [16, 32, 64, 128] 
        },
        'MLP': {
            'class': MLPModel,
            'fixed': {'context_len': 32, 'embed_dim': 64},
            'sweep_key': 'hidden_dim',
            'sweep_values': [64, 128, 256, 512]
        },
        'Attention': {
            'class': AttentionModel,
            'fixed': {'context_len': 32, 'embed_dim': 64},
            'sweep_key': 'num_heads',
            'sweep_values': [1, 2, 4, 8]
        },
        'Transformer': {
            'class': TransformerModel,
            'fixed': {'context_len': 32, 'embed_dim': 64, 'num_heads': 4},
            'sweep_key': 'num_layers',
            'sweep_values': [1, 2, 4]
        }
    }
    
    results = {}
    
    for model_name, config in experiments.items():
        results[model_name] = []
        print(f"\nRunning Sweeps for {model_name}")
        
        best_ll = -float('inf')
        best_run_data = None
        
        for val in config['sweep_values']:
            current_params = config['fixed'].copy()
            current_params[config['sweep_key']] = val
            
            run_id = f"{model_name}_{config['sweep_key']}_{val}"
            data = train_one_run(config['class'], dataset_data, current_params, run_id)

            results[model_name].append({
                'sweep_val': val,
                'test_ll': data['final_test_ll'],
                'flops': data['total_flops'],
                'loss_history': data['train_losses'],
                'params': current_params
            })

            if data['final_test_ll'] > best_ll:
                best_ll = data['final_test_ll']
                best_run_data = data
        
        print(f"\n* Best {model_name}: {config['sweep_key']}={best_run_data['hyperparams'][config['sweep_key']]} (LL: {best_ll:.4f})")
        gen_text = generate_text(best_run_data['model'], TextDataset(text, 32, vocab), "HAMLET:", device=DEVICE)
        print(f"* Generation: {gen_text.replace(chr(10), ' ')}\n")
        
        results[model_name + "_BEST"] = best_run_data

    return results

def plot_deliverable_1(results):
    if not os.path.exists('report_src'): os.makedirs('report_src')
    
    plt.figure(figsize=(10, 6))
    for key in results:
        if "_BEST" in key:
            name = key.replace("_BEST", "")
            plt.plot(results[key]['train_losses'], label=f"{name} (Best)")
    plt.xlabel("Epochs")
    plt.ylabel("Training Loss")
    plt.title("Training Loss vs Epochs")
    plt.legend()
    plt.grid(True)
    plt.savefig("report_src/0_2_training_loss.png")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    model_names = ['Linear', 'MLP', 'Attention', 'Transformer']
    x_labels = ['Context Length', 'Hidden Dim', 'Num Heads', 'Num Layers']
    
    for i, model_name in enumerate(model_names):
        runs = results[model_name]
        x_vals = [r['sweep_val'] for r in runs]
        y_vals = [r['test_ll'] for r in runs]
        
        axes[i].plot(x_vals, y_vals, marker='o', linestyle='-')
        axes[i].set_title(f"{model_name}: LL vs {x_labels[i]}")
        axes[i].set_xlabel(x_labels[i])
        axes[i].set_ylabel("Test Log-Likelihood")
        axes[i].grid(True)
        
    plt.tight_layout()
    plt.savefig("report_src/0_3_ll_vs_hyperparams.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    for model_name in model_names:
        runs = results[model_name]
        flops = [r['flops'] for r in runs]
        lls = [r['test_ll'] for r in runs]
        plt.scatter(flops, lls, s=50, label=model_name)
        plt.plot(flops, lls, linestyle='--', alpha=0.5)

    plt.xscale('log')
    plt.xlabel("Training FLOPs (Log Scale)")
    plt.ylabel("Test Log-Likelihood")
    plt.title("0.4 Test LL vs Training Compute (FLOPs)")
    plt.legend()
    plt.grid(True)
    plt.savefig("report_src/0_4_ll_vs_flops.png")
    plt.close()

if __name__ == "__main__":
    data = run_deliverable_1()
    plot_deliverable_1(data)
    print("\nDone! Plots saved to 'report_src/' folder.")