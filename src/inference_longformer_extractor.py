import argparse
import json
import torch
import jsonlines
import tqdm
import pathlib
from transformers import AutoModel, AutoTokenizer
from torch import nn

class KeywordExtractor(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.longformer = AutoModel.from_pretrained(base_model)
        self.clf = nn.Linear(self.longformer.config.hidden_size, 2)
    def forward(self, input_ids, attention_mask):
        return self.clf(self.longformer(input_ids, attention_mask).last_hidden_state)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    # Find Checkpoint
    ckpt_path = sorted(list(pathlib.Path(args.checkpoint_dir).glob("**/*.ckpt")), key=lambda p: p.stat().st_mtime)[-1]
    print(f"Loading {ckpt_path}")

    # Load Model
    model = KeywordExtractor("allenai/longformer-base-4096")
    state_dict = torch.load(str(ckpt_path))['state_dict']
    # Fix keys (remove 'model.' prefix if exists)
    model.load_state_dict({k: v for k, v in state_dict.items()}, strict=False)
    model.eval()
    if torch.cuda.is_available(): model.cuda()

    tokenizer = AutoTokenizer.from_pretrained("allenai/longformer-base-4096")
    pathlib.Path(args.output_dir).mkdir(exist_ok=True, parents=True)

    # Process Test Set
    with jsonlines.open(f"{args.dataset_dir}/test.jsonl") as f_in, jsonlines.open(f"{args.output_dir}/test.jsonl", "w") as f_out:
        for item in tqdm.tqdm(f_in):
            inputs = tokenizer(item["trunc_input"], return_tensors="pt", truncation=True, max_length=4096)
            if torch.cuda.is_available(): inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                logits = model(**inputs)
                preds = torch.argmax(logits, dim=-1)[0].cpu().numpy()
            
            # Extract Phrases
            tokens = inputs["input_ids"][0].cpu().numpy()
            phrases, curr = [], []
            for i, t in enumerate(tokens):
                if preds[i] == 1: curr.append(t)
                elif curr:
                    phrases.append(tokenizer.decode(curr))
                    curr = []
            
            # Save
            f_out.write({"id": item.get("id", ""), "document": item["trunc_input"], "extracted_keywords": phrases})

if __name__ == "__main__": main()