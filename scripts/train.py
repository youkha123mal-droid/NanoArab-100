import os, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader
from transformers import LlamaConfig, LlamaForCausalLM

SEED = int(os.getenv("SEED", "42"))
STEPS = int(os.getenv("TRAIN_STEPS", "20000"))
BATCH = int(os.getenv("BATCH_SIZE", "2"))
SEQ = int(os.getenv("SEQ_LEN", "1024"))
LR = float(os.getenv("LEARNING_RATE", "3e-4"))
VAL_EVERY = int(os.getenv("VAL_EVERY", "500"))
SAVE_EVERY = int(os.getenv("SAVE_EVERY", "1000"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class RandomBlocks(IterableDataset):
    def __init__(self, path, seq, batches):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq, self.batches = seq, batches
    def __iter__(self):
        for _ in range(self.batches):
            starts = np.random.randint(0, len(self.data)-self.seq-1, size=BATCH)
            x = np.stack([self.data[s:s+self.seq] for s in starts]).astype(np.int64)
            y = np.stack([self.data[s+1:s+self.seq+1] for s in starts]).astype(np.int64)
            yield torch.from_numpy(x), torch.from_numpy(y)

def evaluate(model, val_data, steps=20):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(steps):
            s = random.randrange(0, len(val_data)-SEQ-1)
            x = torch.tensor(np.asarray(val_data[s:s+SEQ], dtype=np.int64)[None, :], device=DEVICE)
            y = torch.tensor(np.asarray(val_data[s+1:s+SEQ+1], dtype=np.int64)[None, :], device=DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(DEVICE=="cuda" and torch.cuda.is_bf16_supported())):
                losses.append(model(input_ids=x, labels=y).loss.item())
    model.train()
    return sum(losses)/len(losses)

def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if DEVICE == "cpu":
        print("WARNING: CPU training is for smoke tests only; full training will be very slow.")
    with open("config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    config = LlamaConfig(**cfg)
    model = LlamaForCausalLM(config).to(DEVICE)  # أوزان عشوائية: لا يوجد نموذج أساس
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    train_ds = RandomBlocks("data/train.bin", SEQ, STEPS)
    train_loader = DataLoader(train_ds, batch_size=None, num_workers=0)
    val = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE=="cuda" and not torch.cuda.is_bf16_supported()))
    model.train()
    for step, (x, y) in enumerate(train_loader, start=1):
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        use_bf16 = DEVICE=="cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(input_ids=x, labels=y).loss
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if step % 20 == 0:
            print(f"step={step}/{STEPS} loss={loss.item():.4f}")
        if step % VAL_EVERY == 0:
            print(f"validation_loss={evaluate(model, val):.4f}")
        if step % SAVE_EVERY == 0:
            model.save_pretrained("checkpoint", safe_serialization=True)
            print("Checkpoint saved.")
        if step >= STEPS:
            break
    model.save_pretrained("output_hf", safe_serialization=True)
    print("Saved output_hf")

if __name__ == "__main__":
    main()
