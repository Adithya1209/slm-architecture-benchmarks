import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os
import time
from data_loader import load_data, TextDataset
from models import TransformerModel
from utils import estimate_flops, generate_text

BATCH_SIZE = 64
EPOCHS = 10
LR = 0.001
DEVICE = torch.device('cuda')

def train_one_run(model_class, dataset_data, hyperparams, run_name, track_test_history=False):
    vocab, text = dataset_data
    context_len = hyperparams.get('context_len', 32)

    dataset = TextDataset(text, context_len, vocab)

    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_data, test_data = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE)

    model = model_class(len(vocab), **hyperparams).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    history = {
        'train_loss': [],
        'test_ll': [],  
        'cumulative_flops': []
    }
    
    flops_per_step = estimate_flops(model, context_len)
    current_total_flops = 0
    
    print(f"[{run_name}] Training on {DEVICE}...")
    model.train()
    
    for epoch in range(EPOCHS):
        epoch_loss = 0
        start_time = time.time()
        
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y[:, -1])
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            current_total_flops += flops_per_step * x.size(0)
        
        avg_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_loss)
        
        if track_test_history:
            model.eval()
            total_ll = 0
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    logits = model(x)
                    loss = criterion(logits, y[:, -1])
                    total_ll -= loss.item()
            avg_test_ll = total_ll / len(test_loader)
            history['test_ll'].append(avg_test_ll)
            history['cumulative_flops'].append(current_total_flops)
            model.train()
            print(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Test LL: {avg_test_ll:.4f}")
        else:
            print(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    if not track_test_history:
        model.eval()
        total_ll = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x)
                loss = criterion(logits, y[:, -1]) 
                total_ll -= loss.item()
        avg_test_ll = total_ll / len(test_loader)
        history['test_ll'] = avg_test_ll
        history['cumulative_flops'] = current_total_flops

    return {
        'model': model,
        'history': history,
        'final_test_ll': history['test_ll'][-1] if isinstance(history['test_ll'], list) else history['test_ll'],
        'dataset_obj': dataset
    }

def run_deliverable_2():
    print("Starting Word-Level Tasks")
    best_config = {
        'context_len': 32,
        'embed_dim': 64,
        'num_heads': 8,
        'num_layers': 4
    }
    
    datasets = ['ptb', 'wikitext2']
    prompts = {
        'ptb': "the school announced that",         # 
        'wikitext2': "The history of machine learning begins" # 
    }
    
    results = {}

    for ds_name in datasets:
        print(f"\nLoading {ds_name} (Word Level) <<<")
        vocab, text = load_data(ds_name, level='word')
        
        if vocab is None:
            continue
            
        print(f"Vocab Size: {len(vocab)} unique words")
        print(f"Total Tokens: {len(text)}")
        
        run_id = f"D2_{ds_name}"
        result = train_one_run(TransformerModel, (vocab, text), best_config, run_id, track_test_history=True)
        results[ds_name] = result
        
        print(f"\nGenerating text for {ds_name}")
        prompt_text = prompts[ds_name]

        prompt_tokens = prompt_text.split() 
        
        gen_out = generate_text(
            result['model'], 
            result['dataset_obj'], 
            prompt_tokens,
            length=100, 
            device=DEVICE
        )
        print(f"Prompt: {prompt_text}")
        print(f"Generated: {gen_out}\n")

    if not os.path.exists('report_src'): os.makedirs('report_src')
    
    for ds_name, res in results.items():
        hist = res['history']
        
        # Plot 1: Training Loss vs Epochs
        plt.figure()
        plt.plot(range(1, EPOCHS+1), hist['train_loss'], marker='o')
        plt.title(f"{ds_name}: Training Loss vs Epochs")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.savefig(f"report_src/d2_{ds_name}_loss.png")
        plt.close()
        
        # Plot 2: Test LL vs Training FLOPs
        plt.figure()
        plt.plot(hist['cumulative_flops'], hist['test_ll'], marker='o', color='orange')
        plt.title(f"{ds_name}: Test Log-Likelihood vs Training FLOPs")
        plt.xlabel("Cumulative Training FLOPs")
        plt.ylabel("Test Log-Likelihood")
        plt.grid(True)
        plt.savefig(f"report_src/d2_{ds_name}_flops.png")
        plt.close()

    print("\nDeliverable 2 Completed.")
    print("Plots saved to 'report_src/'. Copy the generated text above for your report.")

if __name__ == "__main__":
    # You can uncomment run_deliverable_1() if you need to run that too
    # run_deliverable_1()
    
    run_deliverable_2()