import argparse
import logging
import pathlib
import jsonlines
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import recall_score
import tqdm
import os

class KWDataset(Dataset):
    def __init__(self, dataset_filename, base_model, base_model_max_length=4096):
        super().__init__()
        self.data = []
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        
        # Robust loading that works on Windows/Linux
        with jsonlines.open(dataset_filename) as f:
            for item in tqdm.tqdm(f, desc=f"Loading {os.path.basename(dataset_filename)}"):
                if "trunc_input" not in item: continue
                
                input_ids = self.tokenizer(item["trunc_input"], 
                                         max_length=base_model_max_length, 
                                         truncation=True, 
                                         return_tensors="pt")
                
                labels = item.get("trunc_labels", [])
                seq_len = input_ids["input_ids"].shape[1]
                label_tensor = torch.zeros(seq_len, dtype=torch.long)
                valid_len = min(len(labels), seq_len)
                label_tensor[:valid_len] = torch.tensor(labels[:valid_len])
                
                self.data.append({
                    "input_ids": input_ids["input_ids"].squeeze(0),
                    "attention_mask": input_ids["attention_mask"].squeeze(0),
                    "labels": label_tensor
                })

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

def pad_collate(batch):
    input_ids = torch.nn.utils.rnn.pad_sequence([x["input_ids"] for x in batch], batch_first=True, padding_value=1)
    attention_mask = torch.nn.utils.rnn.pad_sequence([x["attention_mask"] for x in batch], batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence([x["labels"] for x in batch], batch_first=True, padding_value=0)
    return input_ids, attention_mask, labels

class KeywordExtractor(pl.LightningModule):
    def __init__(self, base_model, lr=5e-5):
        super().__init__()
        self.save_hyperparameters()
        self.longformer = AutoModel.from_pretrained(base_model)
        self.clf = nn.Linear(self.longformer.config.hidden_size, 2)
        self.loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 0.9]))

    def forward(self, input_ids, attention_mask):
        out = self.longformer(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.clf(out)

    def training_step(self, batch, batch_idx):
        logits = self(batch[0], batch[1])
        loss = self.loss_fn(logits.view(-1, 2), batch[2].view(-1))
        self.log("train/loss", loss)
        return loss

    def configure_optimizers(self): return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--base_model", default="allenai/longformer-base-4096")
    # UPDATED ARGUMENTS
    parser.add_argument("--max_epochs", default=3, type=int)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--accumulate_grad_batches", default=1, type=int)
    parser.add_argument("--lr", default=5e-5, type=float)
    parser.add_argument("--load_ckpt", default=None)
    args = parser.parse_args()

    pl.seed_everything(42)
    dataset_dir = pathlib.Path(args.dataset_dir)
    train_set = KWDataset(str(dataset_dir.joinpath("train.jsonl")), args.base_model)
    
    # Validation fallback
    val_path = dataset_dir.joinpath("validation.jsonl")
    val_set = KWDataset(str(val_path if val_path.exists() else dataset_dir.joinpath("train.jsonl")), args.base_model)

    model = KeywordExtractor(args.base_model, lr=args.lr)
    
    trainer = pl.Trainer(
        default_root_dir=args.checkpoint_dir,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=args.max_epochs,
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_every_n_steps=10
    )
    trainer.fit(model, DataLoader(train_set, batch_size=args.batch_size, collate_fn=pad_collate), DataLoader(val_set, batch_size=args.batch_size, collate_fn=pad_collate))

if __name__ == "__main__": main()