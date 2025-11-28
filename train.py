import os
import math
import argparse
import sys

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from torch.utils.data import Dataset, DataLoader
import torch.amp

from transformers import AutoTokenizer, Adafactor

# allow local imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_deepseek import DeepSeekConfig
from model_deepseek import DeepSeekSmolLM


# ============================================================
# Dataset
# ============================================================

class TextDataset(Dataset):
    def __init__(self, text, tokenizer, block_size):
        self.tokenizer = tokenizer
        self.block_size = block_size

        print("Tokenizing dataset...")
        enc = tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )

        if isinstance(enc["input_ids"][0], list):
            tokens = [t for seq in enc["input_ids"] for t in seq]
        else:
            tokens = enc["input_ids"]

        self.data = torch.tensor(tokens, dtype=torch.long)
        self.length = len(self.data) - block_size - 1

    def __len__(self):
        return max(self.length, 0)

    def __getitem__(self, idx):
        chunk = self.data[idx: idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return {
            "input_ids": x,
            "labels": y,
            "attention_mask": torch.ones_like(x),
        }


def infinite_loader(dl):
    while True:
        for batch in dl:
            yield batch


# ============================================================
# Training Function
# ============================================================

def train(
    data_path,
    tokenizer_path,
    output_dir,
    steps=10000,
    batch_size=1,
    block_size=256,
    lr=3e-4,
    generate_every=1000,
    save_every=1000,
    resume_from=None,
    device=None,
):

    os.makedirs(output_dir, exist_ok=True)

    # Device
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = 1_000_000_000
    print("Loaded tokenizer, vocab size:", len(tokenizer))

    # Data
    text = open(data_path, "r", encoding="utf-8").read()
    dataset = TextDataset(text, tokenizer, block_size=block_size)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    data_iter = infinite_loader(dataloader)

    # Model
    config = DeepSeekConfig()
    model = DeepSeekSmolLM(config).to(device)

    # Optimizer: ADAFACTOR (no optimizer states → saves huge memory)
    optimizer = Adafactor(
        model.parameters(),
        lr=lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )

    # Dummy scheduler
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)

    start_step = 0

    # Resume checkpoint
    if resume_from is not None and os.path.exists(resume_from):
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except:
            print("Warning: could not load optimizer state (expected for Adafactor).")
        start_step = ckpt.get("step", 0)
        print(f"Resumed from step {start_step} at {resume_from}")

    # FP16 scaler
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    loss_fn = nn.CrossEntropyLoss()

    # Wrapped forward function for checkpointing
    def forward_fn(input_ids, attention_mask):
        out = model(input_ids, attention_mask)
        return out["logits"]

    # ============================================================
    # Sampling function
    # ============================================================

    @torch.no_grad()
    def sample_once(prompt="Hello, my name is", max_new_tokens=80, temperature=0.8, top_k=40):
        model.eval()
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        for _ in range(max_new_tokens):
            attn_mask = torch.ones_like(ids, device=device)

            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(ids, attn_mask)
            else:
                out = model(ids, attn_mask)

            logits = out["logits"][:, -1, :]
            logits = logits / temperature

            if top_k > 0:
                v, idx = torch.topk(logits, top_k, dim=-1)
                probs = torch.softmax(v, dim=-1)
                next_token = idx[0, torch.multinomial(probs, 1)]
            else:
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, 1)[0]

            next_token = next_token.view(1, 1)
            ids = torch.cat([ids, next_token], dim=1)

            if tokenizer.eos_token_id is not None and next_token.item() == tokenizer.eos_token_id:
                break

        return tokenizer.decode(ids[0].tolist())

    # ============================================================
    # Training Loop
    # ============================================================

    model.train()
    global_step = start_step

    for step in range(start_step, steps):
        batch = next(data_iter)

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attn_mask = batch["attention_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        # -----------------------------------------
        # FP16 autocast + gradient checkpointing
        # -----------------------------------------
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                #logits = checkpoint.checkpoint(forward_fn, input_ids, attn_mask)
                out = model(input_ids, attn_mask)
                logits = out["logits"]

                loss = loss_fn(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        else:
            logits = checkpoint.checkpoint(forward_fn, input_ids, attn_mask)
            loss = loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        global_step += 1

        if global_step % 50 == 0:
            print(f"Step {global_step} | Loss {loss.item():.4f}")

        if generate_every > 0 and global_step % generate_every == 0:
            print("\n=== SAMPLE ===")
            print(sample_once())
            print("==============\n")

        if save_every > 0 and global_step % save_every == 0:
            save_path = os.path.join(output_dir, f"step_{global_step}.pt")
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "step": global_step,
                    "config": config.__dict__,
                },
                save_path,
            )
            print("Saved checkpoint:", save_path)

    final = os.path.join(output_dir, "final.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "step": global_step,
            "config": config.__dict__,
        },
        final,
    )
    print("Training complete. Saved:", final)


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--tokenizer_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./checkpoints_deepseek")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--block_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--generate_every", type=int, default=1000)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--resume_from", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        data_path=args.data_path,
        tokenizer_path=args.tokenizer_path,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        lr=args.lr,
        generate_every=args.generate_every,
        save_every=args.save_every,
        resume_from=args.resume_from,
    )
