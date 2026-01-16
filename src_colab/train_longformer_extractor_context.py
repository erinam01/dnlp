import argparse
import logging
import pathlib

import jsonlines
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import tqdm
import transformers
from rouge_score import rouge_scorer
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer
from bedrock_utils import predict_one_eg_mistral, predict_one_eg_claude_instant
from zs_summarization import SegExtTopK
from prompts import (
    ZS_NAIVE_PROMPT_STR_FOR_MISTRAL,
    ZS_NAIVE_PROMPT_STR_FOR_CLAUDE,
    ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL,
    ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE,
)

class KWDatasetContext(Dataset):

# 1. Scans the text for phrases that match the summary.
# 2. Labels those phrases 1 and everything else 0.
# 3. Masks non-phrase text with -100 so the model ignores it.

    def __init__(
            self,
            dataset_filename,
            base_model, #name of the tokenizer to use, eg allenai/longformer-base-4096; it does the tokenizing
            example_kw_hit_threshold=3, #how many important keywords must be in an example for it to be kept
            base_model_max_length=4096, # max tokens for the model
            hide_gt=False, # a switch for testing; if true, no ground truth keywords are used to label important keywords (for evaluation)
    ): #will run once when you call the program
    
        super().__init__()
        self.data = []
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True) #rouge scorer to evaluate keyword quality

        if hide_gt:
            assert example_kw_hit_threshold == 0

        with jsonlines.open(dataset_filename) as f:
            self.raw_dataset = list(f)

        pos_cc = 0
        neg_cc = 0
        #will open the file and loops through every example (item)
        for idx, item in tqdm.tqdm(enumerate(self.raw_dataset), total=len(self.raw_dataset),
                                   desc="process data"):
            x = [0]
            y = [-100] #initialize as IGNORE
            example_kw_hit_cc = 0

            #TRUNC_INPUT PHRASES: list of phrases in the input text with their positions
                # The pre-processing step has already chopped the article into chunks (e.g., "The cat", "sat", "on the mat")
                # The model's job is to look at this list and pick the winners
            #TRUNC_OUTPUT: tolenized summary as provided by humans
            # compare each input phrase to each output phrase using ROUGE; if they have same keywords they will have good overlap

            selected_keyword_strs = set()
            if not hide_gt:
                for kw in item["trunc_input_phrases"]:
                    best_rouge_f = 0
                    best_rouge_p = 0
                    best_rouge_r = 0
                    for ent in item["trunc_output_phrases"]:
                        score = scorer.score(target=ent["phrase"], prediction=kw["phrase"])
                        best_rouge_f = max(best_rouge_f, score["rouge1"].fmeasure)
                        best_rouge_p = max(best_rouge_p, score["rouge1"].precision)
                        best_rouge_r = max(best_rouge_r, score["rouge1"].recall)
                    if best_rouge_f >= 0.6 or best_rouge_p >= 0.8 or best_rouge_r >= 0.8:
                        selected_keyword_strs.add(kw["phrase"])
            #ROUGE score: a metric for evaluating a generated summary against reference summaries
            # if it's a good overalap (F1 score > 0.6 (or high precision/recall) then add to selected keywords selected_keyword_strs

            current_text_index = 0
            for kw_info in item["trunc_input_phrases"]: 
                if current_text_index < kw_info["index"]:
                    content = item["trunc_input"][current_text_index: kw_info["index"]]
                    content_tokens = self.tokenizer(content)["input_ids"][1:-1]
                    x.extend(content_tokens)
                    y.extend([-100] * len(content_tokens)) #-100 means ignore in PyTorch loss functions
                    assert len(content_tokens)
                else: 
                    if current_text_index != 0:
                        content_tokens = self.tokenizer(" ")["input_ids"][1:-1] #tokenizes that word
                        x.extend(content_tokens) #tokenize the word
                        y.extend([-100] * len(content_tokens))
                        assert len(content_tokens)

                format_kw = f"{kw_info['phrase']}"
                input_ids = self.tokenizer(format_kw)["input_ids"][1:-1]

                # if the keyword is in the selected keywords (based on ROUGE with ground truth), MEANING it's important
                if not hide_gt and kw_info["phrase"] in selected_keyword_strs:
                    labels = [1] * len(input_ids) #IMPORTANT
                else:
                    labels = [0] * len(input_ids)# NOT IMPORTANT

                if labels[-1] == 1:
                    example_kw_hit_cc += 1

                assert y[-1] == -100
                x.extend(input_ids)
                y.extend(labels)
                assert len(labels)
                current_text_index = kw_info["index"] + len(kw_info["phrase"])

            if current_text_index < len(item["trunc_input"]):
                content = item["trunc_input"][current_text_index:]
                content_tokens = self.tokenizer(content)["input_ids"][1:-1]
                x.extend(content_tokens)
                y.extend([-100] * len(content_tokens))

            # cut the lists to 4096 tokens to fit the Longformer
            x = x[: base_model_max_length - 1]
            y = y[: base_model_max_length - 1]
            x.extend([2])
            y.extend([-100])

            x = torch.tensor(x).long()
            y = torch.tensor(y).long()

            # ### CHANGED FOR RL: Extract the raw reference summary ###
            # We assume the key is "raw_output" based on zs_summarization.py
            raw_summary = item.get("raw_output", "") # --> ITEM COMES FROM zs_summarization.py
            # ### CHANGED FOR RL: Append raw_summary to the data tuple ###
            self.data.append((x, y, idx))

            if example_kw_hit_cc >= example_kw_hit_threshold: #only keep examples with at least this many important keywords
                # We assume the key is "raw_output" based on zs_summarization.py
                raw_summary = item.get("raw_output", "")
                self.data.append((x, y, idx))
                pos_cc += torch.sum(y == 1).numpy()
                neg_cc += torch.sum(y == 0).numpy()

        logging.info(f"keyword ratio {pos_cc / (pos_cc + neg_cc)}")
        logging.info(f"Dataset size: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # ### # This now returns a tuple of size 4: (x, y, idx, raw_summary)
        # ### the RL agent will need the correct answer as well to understand
        return self.data[idx]

class KeywordExtractorClf(pl.LightningModule):
    def __init__(self, base_model):
        super().__init__()
        self.clf = AutoModelForTokenClassification.from_pretrained(base_model, num_labels=2)
        # the actual transformer, takes the tokenized input and classifies each token as important or not
        # num_labels=2 means binary classification (important or not)
        # LONGFORMER (400M+ parameters) reads the text and ''''understands'''' it, ie he understands the word CAT
        # and the context in which it is used
        # TOKEN CLASSIFICATOR: a tiny linear layer sitting on top of the LONG-FORMER --> it will take the phrase
        # and predict its importance
        self.validation_step_outputs = []

    def predict_step(self, batch, batch_idx):
        # this is where the model starts to learn; or at least it tries
        # it skips the -100 labels; it doesn't look at the values (1 or 0) to cheat;
        # it only tries to predict, and eventually check how well it did in validation_step (by looking at 1 or 0 labels)
        x, y, idx = batch 
        assert x.size(0) == 1
        # technically this is a binary problem, so sigmoid should theoretically be used
        # fbecause of the architecture  AutoModelForTokenClassification  we change and use softmax
        logits = F.log_softmax(self.clf(x)[0], dim=-1) #logits are the model's raw predictions for each token
        # the list of scores for each token being important or not
        # turns raw numbers into log-probabilities (closer to 0 means more likely)
        # eg index 0: not important --> low score -2.5, index 1: important --> high score -0.5

        kw_count = 0
        score_and_label = []

        current_logits = 0
        current_len = 0
        current_in_phrase = False

        for i in range(x.size(1)):
            if y[0][i] != -100: # skip structural tokens
                if not current_in_phrase:
                    current_in_phrase = True # set current_in_phrase to true--> we just entered a PHRASE!
                current_logits += logits[0][i][1] # we grab the model's score for "important" (index 1). let's say for starters 
                # it's -0.5 --> note that when backpropagating, the model will try to make this number higher (closer to 0) if the label is 1 (important)
                # so the logits actual value will change at each iteration of the model
                current_len += 1
            else: #means we are at ".", " ", or other non-phrase tokens
                if current_in_phrase:
                    current_in_phrase = False # we just exited a PHRASE! we need to specify it to change the length
                    score_and_label.append({"kw_index": kw_count, "score": float(current_logits / current_len)})
                    # averages the score of the whole phrase
                    # ie CAT will have quite a high score, while THE will lower it a bit; so the model
                    # will average the score over the words
                    kw_count += 1
                    current_logits = 0
                    current_len = 0

        return {"id": int(idx[0]), "score": score_and_label}
        # returns dictionary of lists
        # ex: --> {
            #"id": 123, 
                #"score": [
                    # {"kw_index": 0, "score": -0.15},  # "The cat" (High score) --> e ^ (-0.15) = 86%
                    # {"kw_index": 1, "score": -2.0}    # "sat" (Low score)      --> e ^ (-2.0)  = 13%
                #]
            #}
            #later the inference script will sort these and pick the top one (in this case "The cat") to put in the prompt

    # ### OLD TRAINING STEP
    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        assert x.size(0) == 1
        logits = self.clf(x)[0] #the model guesses
        loss = F.cross_entropy(logits[0], y[0], reduction="sum", weight=torch.Tensor([0.1, 1]).float().to(self.device))
        # logits[0] = our prediction, y[0] = ground truth
        # CLASS BALANCING
        # 0.1 Penalty for misclassifying a boring phrase --> accidentally flagged a boring word as important
        # ====> at the worst provides useless context
        # 1.0 Penalty for misclassifying an IMPORTANT phrase --> missed a keyword
        # ====> miss the point of the summary
        # reduction="sum": adds up the total error for all tokens in the document
        self.log("train/loss", loss)
        self.log("train/std", logits[0, :, 1].std())
        return loss

    def validation_step(self, batch, batch_idx):
        # This runs periodically (e.g., end of every epoch). It doesn't update weights; it just grades the model
        # for now only records info, another function will deal with updating model
        # runs for each document
        x, y, _ = batch
        assert x.size(0) == 1
        logits = self.clf(x)[0]
        loss = (
            F.cross_entropy(logits[0], y[0], reduction="sum", weight=torch.Tensor([0.1, 1]).float().to(self.device))
            .cpu()
            .numpy()
        )
        logits = F.log_softmax(logits, dim=-1)

        n = x.size(1)

        score_and_label = []

        logits = logits.cpu().numpy()
        y = y.cpu().numpy()

        current_logits = 0
        current_len = 0
        current_in_phrase = False

        # in this loop logic is identical to training step
        # EXCEPT --> we also keep track of error wrt to ground truth labels y
        for i in range(x.size(1)):
            if y[0][i] != -100:
                if not current_in_phrase:
                    current_in_phrase = True
                current_logits += logits[0][i][1]
                current_len += 1
            else:
                if current_in_phrase:
                    current_in_phrase = False
                    score_and_label.append(
                        {"index": i, "logits": float(current_logits / current_len), "label": y[0][i - 1]}
                    )
                    # here at the end of each phtase we save the predicted averaged importance score,
                    # but also the ground truth/LABEL to measure difference
                    current_logits = 0
                    current_len = 0

        score_and_label = sorted(score_and_label, key=lambda item: (item["logits"], -item["index"]), reverse=True)
        # item[logits], -item[index] --> TIE BREAKER
        # sort by highest words for first, so inference will put those first, up to the point the user wants (ie a summary of 10 words)
        # and then connect them together (same as training)

        step_output = {
            "loss": loss,
            "logits_std": np.std([item["logits"] for item in score_and_label]),
            "logits_std_all": np.std(logits[0, :, 1]),
        }
        # ADDED LOGIC FROM TRAINING
        for top_k in [5, 10, 20]: # checks the top 5, 10, and 20 phrases
            # Precision: Out of the top K I picked, how many were actually right?
            step_output[f"precision_{top_k}"] = np.mean([item["label"] for item in score_and_label[:top_k]])
            # Recall: Out of ALL the right answers in the text, how many did I find?
            step_output[f"recall_{top_k}"] = np.sum([item["label"] for item in score_and_label[:top_k]]) / np.sum(
                [item["label"] for item in score_and_label]
            )
        self.validation_step_outputs.append(step_output)

        # example: 
        # Text has 4 salient phrases total.
        # Model picks Top 5 phrases.3 of them are correct.
        # Precision@5: 3/5 = 60%
        # Recall@5: 3/4 = 75%

    def on_validation_epoch_end(self):
        # this runs after ALL documents are checked
        # It averages the scores from all documents to give a final "Exam Grade" for the epoch
        for top_k in [5, 10, 20]:
            self.log(
                f"val/precision_{top_k}",
                float(np.mean([item[f"precision_{top_k}"] for item in self.validation_step_outputs])),
                sync_dist=True,
            )
            self.log(
                f"val/recall_{top_k}",
                float(np.mean([item[f"recall_{top_k}"] for item in self.validation_step_outputs])),
                sync_dist=True,
            )
        self.log("val/loss", float(np.mean([item["loss"] for item in self.validation_step_outputs])), sync_dist=True)
        self.log(
            "val/logits_std",
            float(np.mean([item["logits_std"] for item in self.validation_step_outputs])),
            sync_dist=True,
        )
        self.log(
            "val/logits_std_all",
            float(np.mean([item["logits_std_all"] for item in self.validation_step_outputs])),
            sync_dist=True,
        )
        # sync_dist=True: Needed if you train on multiple GPUs (keeps numbers in sync

        self.validation_step_outputs.clear()

    def configure_optimizers(self):
        # AdamW: The standard optimizer for Transformers
        # lr=1e-4: Learning Rate. How big of a step to take
        # weight_decay=0.01: Regularization (keeps weights small to prevent overfitting)
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=0.01)
        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer, num_training_steps=self.trainer.estimated_stepping_batches, num_warmup_steps=100
        )
        # Warmup: For the first 100 steps, it increases the learning rate from 0 to 1e-4
        # This prevents the model from getting shocked at the very beginning of training
        # Linear Decay: After 100 steps, it slowly lowers the learning rate to 0
        # This helps the model settle into the best solution finely.
        scheduler = {"scheduler": scheduler, "interval": "step", "frequency": 1}
        return [optimizer], [scheduler]


    def get_summary_reward(self, selected_phrases_list, reference_summaries):
        rewards = []
        
        # Loop over batch (usually size 1)
        for i, phrases in enumerate(selected_phrases_list):
            reference = reference_summaries[i]
            
            # 1. Construct Prompt
            # We manually format the keywords string
            keywords_str = "; ".join([p["phrase"] for p in phrases])
            
            # Use the template from prompts.py
            if self.llm_model_name == "mistral":
                prompt_template = ZS_KEYWORD_PROMPT_STR_FOR_MISTRAL["cnn"] # or dataset name
            else:
                prompt_template = ZS_KEYWORD_PROMPT_STR_FOR_CLAUDE["cnn"]
                
            # Note: We need the original text 'trunc_input' here. 
            # You might need to add 'raw_text' to your batch in KWDatasetContext to make this easy!
            # For now, let's assume we have it or pass it.
            prompt = prompt_template.replace("<keywords>", keywords_str)
            
            # 2. Call LLM (The Environment)
            # This uses the function you analyzed earlier
            try:
                if self.llm_model_name == "mistral":
                    generated_summary = predict_one_eg_mistral({"prompt_input": prompt})
                else:
                    generated_summary = predict_one_eg_claude_instant({"prompt_input": prompt})
            except Exception as e:
                print(f"LLM Failed: {e}")
                generated_summary = ""

            # 3. Calculate ROUGE (The Reward)
            # Using the scorer from rouge_score
            scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
            scores = scorer.score(target=reference, prediction=generated_summary)
            
            # We use ROUGE-1 F-Measure as the reward signal
            rewards.append(torch.tensor(scores["rouge1"].fmeasure))
            
        return torch.stack(rewards).to(self.device)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser("Train longformer keyword extractor.")
    parser.add_argument("--dataset_dir", required=True, type=str, help="directory of train and validation data.")
    parser.add_argument("--checkpoint_dir", required=True, type=str, help="directory to save checkpoints.")
    parser.add_argument("--seed", default=42, type=int, help="random seed for trainer.")
    parser.add_argument(
        "--base_model", default="allenai/longformer-base-4096", type=str, help="Backbone pre-trained model."
    )
    parser.add_argument("--load_ckpt", default=None, type=str, help="Pretrained ckpt.")

    args = parser.parse_args()

    pl.seed_everything(args.seed)

    dataset_dir = pathlib.Path(args.dataset_dir).expanduser()
    train_set = KWDatasetContext(
        dataset_filename=str(dataset_dir.joinpath("train.jsonl")),
        base_model=args.base_model,
        example_kw_hit_threshold=1,
    ) # load data, tokenize input phrases and human summaries, return tensors with both that use
    # the model's dictionary
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    # train the model, returns importance scores
    val_set = KWDatasetContext(
        dataset_filename=str(dataset_dir.joinpath("validation.jsonl")), base_model=args.base_model
    )
    #same as beforebut now we validate
    val_loader = DataLoader(val_set, batch_size=1, shuffle=True)

    if args.load_ckpt:
        model = KeywordExtractorClf.load_from_checkpoint(args.load_ckpt, base_model=args.base_model)
    else:
        model = KeywordExtractorClf(base_model=args.base_model)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=2,
        monitor="val/recall_20",
        mode="max",
        every_n_epochs=1,
        filename="epoch_{epoch:02d}-step_{step:06d}-recall20_{val/recall_20:.3f}",
        auto_insert_metric_name=False,
    )

    trainer = pl.Trainer(
        max_epochs=10,
        callbacks=[checkpoint_callback],
        default_root_dir=args.checkpoint_dir,
        strategy="ddp_find_unused_parameters_true",
        log_every_n_steps=1,
    )

    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    # run train and validation (model deals with this part it's fine)


if __name__ == "__main__":
    main()
