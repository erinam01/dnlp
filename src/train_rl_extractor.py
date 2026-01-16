import argparse
import logging
import pathlib
import jsonlines
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
from rouge_score import rouge_scorer
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
# Import local helper (ensure bedrock_utils.py exists!)
try:
    from bedrock_utils import predict_one_eg_mistral, predict_one_eg_claude_instant
except ImportError:
    # Dummy fallback if file is missing, just to let script load
    predict_one_eg_mistral = lambda x: ""
    predict_one_eg_claude_instant = lambda x: ""
from prompts import ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL, ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE

class RLPromptBuilder:
    def __init__(self, model_name="mistral"):
        self.templates = ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL if model_name == "mistral" else ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE
    def build(self, phrases, text):
        kw_str = "; ".join(sorted(list(set([p["phrase"] for p in phrases])), key=len)) + "."
        # Handle cases where dataset_name isn't in templates
        template = self.templates.get("cnn", self.templates[list(self.templates.keys())[0]])
        return template.replace("<text>", text).replace("<keywords>", kw_str)

class KWDatasetRL(Dataset):
    def __init__(self, filename, base_model):
        self.data = []
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        with jsonlines.open(filename) as f:
            for i, item in enumerate(tqdm.tqdm(f, desc="Loading RL Data")):
                tokens = tokenizer(item.get("trunc_input", ""), max_length=4096, truncation=True, return_tensors="pt")
                self.data.append((tokens["input_ids"].squeeze(0), tokens["attention_mask"].squeeze(0), item.get("raw_output", ""), item.get("trunc_input", "")))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

class PPOKeywordExtractor(pl.LightningModule):
    def __init__(self, base_model, llm_name="mistral", lr=1e-5, clip_eps=0.2, ppo_epochs=4):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self.longformer = AutoModel.from_pretrained(base_model)
        self.actor = nn.Linear(self.longformer.config.hidden_size, 2)
        self.critic = nn.Linear(self.longformer.config.hidden_size, 1)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.prompt_builder = RLPromptBuilder(llm_name)
        self.rollout_buffer = []

    def forward(self, ids, mask):
        out = self.longformer(ids, mask).last_hidden_state
        return self.actor(out), self.critic(out[:, 0, :])

    def get_reward(self, phrases, summary, text):
        prompt = self.prompt_builder.build(phrases, text)
        try:
            gen = predict_one_eg_mistral({"prompt_input": prompt}) if self.hparams.llm_name == "mistral" else predict_one_eg_claude_instant({"prompt_input": prompt})
        except: gen = ""
        return rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True).score(summary, gen)["rouge1"].fmeasure

    def training_step(self, batch, _):
        ids, mask, raw_sum, raw_txt = batch
        with torch.no_grad():
            logits, val = self(ids, mask)
            dist = torch.distributions.Bernoulli(F.softmax(logits, -1)[:, :, 1])
            action = dist.sample()
            
            # Decode phrases
            tokens = ids[0].cpu().numpy()
            sel_mask = action[0].cpu().numpy()
            phrases, curr = [], []
            for i, t in enumerate(tokens):
                if sel_mask[i] == 1 and mask[0][i] == 1: curr.append(t)
                elif curr: 
                    phrases.append({"phrase": self.tokenizer.decode(curr)})
                    curr = []
            
            reward = self.get_reward(phrases, raw_sum[0], raw_txt[0])
            
        self.rollout_buffer.append({"ids": ids, "mask": mask, "act": action, "log_prob": dist.log_prob(action).sum(1), "rew": reward, "val": val})

        if len(self.rollout_buffer) >= 4:
            self.ppo_update()
            self.rollout_buffer = []

    def ppo_update(self):
        opt = self.optimizers()
        rews = torch.tensor([x["rew"] for x in self.rollout_buffer], device=self.device)
        # Simple Advantage
        if rews.std() > 1e-8:
             advs = (rews - rews.mean()) / (rews.std() + 1e-8)
        else:
             advs = rews - rews.mean()
        
        for _ in range(self.hparams.ppo_epochs):
            loss_sum = 0
            for i, sample in enumerate(self.rollout_buffer):
                logits, new_val = self(sample["ids"], sample["mask"])
                dist = torch.distributions.Bernoulli(F.softmax(logits, -1)[:, :, 1])
                new_lp = dist.log_prob(sample["act"]).sum(1)
                ratio = torch.exp(new_lp - sample["log_prob"])
                surr = torch.min(ratio * advs[i], torch.clamp(ratio, 1.0-0.2, 1.0+0.2) * advs[i])
                loss = -surr.mean() + 0.5 * F.mse_loss(new_val.squeeze(), torch.tensor(sample["rew"], device=self.device).float())
                
                opt.zero_grad()
                self.manual_backward(loss)
                opt.step()
                loss_sum += loss.item()
            self.log("train/ppo_loss", loss_sum / 4, prog_bar=True)
            self.log("train/avg_reward", rews.mean(), prog_bar=True)
            
    def configure_optimizers(self): return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--base_model", default="allenai/longformer-base-4096")
    parser.add_argument("--load_ckpt", default=None)
    parser.add_argument("--max_epochs", default=2, type=int)
    args = parser.parse_args()
    
    dataset_dir = pathlib.Path(args.dataset_dir)
    train_set = KWDatasetRL(str(dataset_dir.joinpath("train.jsonl")), args.base_model)
    model = PPOKeywordExtractor(args.base_model)
    
    # Load Weights
    if args.load_ckpt:
        d = torch.load(args.load_ckpt)['state_dict']
        # Remap keys from Supervised -> RL model
        new_d = {k.replace("clf", "actor"): v for k, v in d.items() if "clf" in k or "longformer" in k}
        model.load_state_dict(new_d, strict=False)

    trainer = pl.Trainer(default_root_dir=args.checkpoint_dir, accelerator="gpu", devices=1, max_epochs=args.max_epochs, log_every_n_steps=1)
    trainer.fit(model, DataLoader(train_set, batch_size=1, shuffle=True))

if __name__ == "__main__": main()