import argparse
import logging
import pathlib
import jsonlines
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm
import transformers
from rouge_score import rouge_scorer
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer

# --- IMPORTS FROM EXISTING PROJECT ---
from prompts import ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL, ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE
from bedrock_utils import predict_one_eg_mistral, predict_one_eg_claude_instant

# ==========================================
# 1. HELPER: PROMPT BUILDER
# ==========================================
class RLPromptBuilder:
    def __init__(self, model_name="mistral", dataset_name="cnn"):
        self.model_name = model_name
        self.templates = ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL if model_name == "mistral" else ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE
        self.dataset_name = dataset_name if dataset_name in self.templates else "cnn"

    def build(self, selected_phrases, raw_text):
        unique_phrases = sorted(list(set([p["phrase"].strip() for p in selected_phrases])), key=len)
        formatted_keywords = "; ".join(unique_phrases) + "."
        template = self.templates[self.dataset_name]
        return template.replace("<text>", raw_text).replace("<keywords>", formatted_keywords)

# ==========================================
# 2. DATASET (Kept Simple)
# ==========================================
class KWDatasetRL(Dataset):
    def __init__(self, dataset_filename, base_model, base_model_max_length=4096):
        super().__init__()
        self.data = []
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        
        # We only need the raw text and ground truth to run the environment
        with jsonlines.open(dataset_filename) as f:
            raw_dataset = list(f)

        for idx, item in tqdm.tqdm(enumerate(raw_dataset), total=len(raw_dataset), desc="Loading Data"):
            # Minimal tokenization just to get input tensors
            trunc_input = item.get("trunc_input", "")
            tokens = self.tokenizer(trunc_input, max_length=base_model_max_length, truncation=True, return_tensors="pt")
            
            input_ids = tokens["input_ids"].squeeze(0)
            attention_mask = tokens["attention_mask"].squeeze(0)
            
            # Identify valid phrase start positions (simplification for RL: any token can be a start)
            # In a full implementation, you'd map phrases to tokens strictly.
            # Here we let the model select any token mask, but we'll mask padding.
            
            raw_summary = item.get("raw_output", "")
            self.data.append((input_ids, attention_mask, idx, raw_summary, trunc_input))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# ==========================================
# 3. PPO MODEL ARCHITECTURE
# ==========================================
class PPOKeywordExtractor(pl.LightningModule):
    def __init__(self, base_model, llm_model_name="mistral", lr=1e-5, gamma=0.99, lam=0.95, clip_epsilon=0.2, ppo_epochs=4):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False # <--- CRITICAL FOR PPO

        # 1. Base Transformer (Shared Body)
        self.longformer = AutoModel.from_pretrained(base_model)
        hidden_size = self.longformer.config.hidden_size

        # 2. Actor Head (Policy): Predicts "Is this phrase important?" (Binary)
        self.actor = nn.Linear(hidden_size, 2)
        
        # 3. Critic Head (Value): Predicts "How good is this document state?" (Scalar)
        self.critic = nn.Linear(hidden_size, 1)

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.prompt_builder = RLPromptBuilder(model_name=llm_model_name)
        
        # Buffers for PPO
        self.rollout_buffer = []

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.lr)

    def forward(self, input_ids, attention_mask):
        # Run Longformer
        outputs = self.longformer(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = outputs.last_hidden_state # [Batch, Seq, Hidden]
        
        # Actor: Logits for each token [Batch, Seq, 2]
        actor_logits = self.actor(sequence_output)
        
        # Critic: Value for the whole document [Batch, 1]
        # We use the [CLS] token (index 0) as the document representation
        cls_token = sequence_output[:, 0, :]
        value = self.critic(cls_token)
        
        return actor_logits, value

    def get_reward(self, selected_phrases, raw_summary, raw_input):
        # 1. Build Prompt
        prompt = self.prompt_builder.build(selected_phrases, raw_input)
        
        # 2. Fake LLM / Real LLM Inference
        try:
            if self.hparams.llm_model_name == "mistral":
                gen_summary = predict_one_eg_mistral({"prompt_input": prompt})
            else:
                gen_summary = predict_one_eg_claude_instant({"prompt_input": prompt})
        except:
            gen_summary = ""

        # 3. ROUGE Reward
        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
        scores = scorer.score(target=raw_summary, prediction=gen_summary)
        return scores["rouge1"].fmeasure

    def training_step(self, batch, batch_idx):
        input_ids, attention_mask, idx, raw_summary, raw_input = batch
        # Batch size is always 1 for this implementation to keep things simple
        
        # --- PHASE 1: ROLLOUT (Collect Data) ---
        with torch.no_grad():
            actor_logits, value = self(input_ids, attention_mask)
            
            # Sample Action
            probs = F.softmax(actor_logits, dim=-1)[:, :, 1] # Prob of class 1
            dist = torch.distributions.Bernoulli(probs)
            action = dist.sample() # 0 or 1
            log_prob = dist.log_prob(action).sum(dim=1) # Log prob of the *sequence*
            
            # Decode Phrases
            selected_phrases = []
            tokens = input_ids[0].cpu().numpy()
            mask = action[0].cpu().numpy()
            curr_phrase = []
            for i, t in enumerate(tokens):
                if mask[i] == 1 and attention_mask[0][i] == 1:
                    curr_phrase.append(t)
                else:
                    if curr_phrase:
                        selected_phrases.append({"phrase": self.tokenizer.decode(curr_phrase)})
                        curr_phrase = []
            
            # Get Reward from Environment
            reward = self.get_reward(selected_phrases, raw_summary[0], raw_input[0])
            
        # Store in buffer
        self.rollout_buffer.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "action": action,
            "old_log_prob": log_prob,
            "reward": reward,
            "value": value
        })
        
        # --- PHASE 2: PPO UPDATE (Train) ---
        # Update every 4 steps (Accumulate gradients simulation)
        if len(self.rollout_buffer) >= 4:
            self.ppo_update()
            self.rollout_buffer = []

    def ppo_update(self):
        optimizer = self.optimizers()
        
        # 1. Compute Advantages (Simplified GAE)
        # Since episodes are length 1 (document -> summary -> done), GAE simplifies.
        # Advantage = Reward - Value
        
        rewards = torch.tensor([x["reward"] for x in self.rollout_buffer], device=self.device)
        old_values = torch.cat([x["value"] for x in self.rollout_buffer]).squeeze()
        advantages = rewards - old_values
        
        # Normalize advantages (Stable Baselines trick)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 2. PPO Epochs
        for _ in range(self.hparams.ppo_epochs):
            total_loss = 0
            for i, sample in enumerate(self.rollout_buffer):
                # Re-run model to get new logits/values (computational graph attached)
                actor_logits, new_value = self(sample["input_ids"], sample["attention_mask"])
                
                # New Log Prob
                probs = F.softmax(actor_logits, dim=-1)[:, :, 1]
                dist = torch.distributions.Bernoulli(probs)
                new_log_prob = dist.log_prob(sample["action"]).sum(dim=1)
                
                # Ratio
                ratio = torch.exp(new_log_prob - sample["old_log_prob"])
                
                # Surrogate Loss (The "Clip" part)
                adv = advantages[i]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.hparams.clip_epsilon, 1.0 + self.hparams.clip_epsilon) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value Loss (Critic learning)
                value_loss = F.mse_loss(new_value.squeeze(), torch.tensor(sample["reward"], device=self.device).float())
                
                # Total Loss
                loss = policy_loss + 0.5 * value_loss
                
                optimizer.zero_grad()
                self.manual_backward(loss)
                optimizer.step()
                total_loss += loss.item()
            
            self.log("train/ppo_loss", total_loss / len(self.rollout_buffer), prog_bar=True)
            self.log("train/avg_reward", rewards.mean(), prog_bar=True)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser("Train PPO Extractor.")
    parser.add_argument("--dataset_dir", required=True, type=str)
    parser.add_argument("--checkpoint_dir", required=True, type=str)
    parser.add_argument("--base_model", default="allenai/longformer-base-4096", type=str)
    parser.add_argument("--load_ckpt", default=None, type=str)
    args = parser.parse_args()

    pl.seed_everything(42)
    
    dataset_dir = pathlib.Path(args.dataset_dir).expanduser()
    train_set = KWDatasetRL(str(dataset_dir.joinpath("train.jsonl")), args.base_model)
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    
    # Load warm-started weights if available
    # Note: We load strictly, but unexpected keys (head mismatch) might occur if structure changed.
    # We allow strict=False for the transition from Supervised Clf to PPO Actor-Critic
    model = PPOKeywordExtractor(args.base_model)
    
    if args.load_ckpt:
        print(f"Loading weights from {args.load_ckpt}")
        checkpoint = torch.load(args.load_ckpt)
        # We only want to load the Longformer body and maybe the actor head
        # We have to manually filter keys because PPOKeywordExtractor structure != KeywordExtractorClf
        state_dict = checkpoint['state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if "clf" in k:
                # Map old 'clf' to new 'actor'
                new_key = k.replace("clf", "actor")
                new_state_dict[new_key] = v
            elif "longformer" in k:
                new_state_dict[k] = v
        
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        print(f"Loaded keys. Missing (Expected for Critic): {missing}")

    trainer = pl.Trainer(
        max_epochs=2, 
        default_root_dir=args.checkpoint_dir,
        accelerator="gpu",
        devices=1,
        log_every_n_steps=1
    )
    trainer.fit(model, train_loader)

if __name__ == "__main__":
    main()