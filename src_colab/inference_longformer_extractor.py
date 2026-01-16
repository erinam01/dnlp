import argparse
import copy
import glob
import logging
import pathlib

import jsonlines
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from train_longformer_extractor_context import KWDatasetContext, KeywordExtractorClf


#SCENARIO A:
# Dataset: CNN/DailyMail (News).
# Split:
# - Train (80%): You train SigExt on 80% of the news articles. It learns "In news articles, the salient info is usually the who, when, and where."
# - Validation/Test (20%): You run inference_longformer_extractor.py on the remaining 20%.
# Summarization: You generate summaries for that 20% test set using the keyphrases SigExt found

#SCENARIO B:  --> transfer
# look at the paper: "General Purpose" (GP-SigExt)
"""
Dataset 1 (Training): You train SigExt on 7 different datasets (News, Patents, Laws, Chats, etc.).
Dataset 2 (Application): You take that trained model and run inference_longformer_extractor.py on a totally new dataset (e.g., Medical Reports) that the model has never seen.
Summarization: You generate summaries for the Medical Reports.
Goal: To prove the model learned the universal concept of "Importance" and can apply it anywhere without retraining.
"""

# FIND BEST CHECKPOINT (check with validation scores), IE BEST MODEL PARAMETERS WE FOUND FROM TR+VAL

def find_best_checkpoint(checkpoint_dir):

    # when training you save many checkpoints (ie, one every epoch)
    # you dont necessarily want the last one (which may have overfitted) --> you want the best one
    #ie save the one with the best score

    candidates = sorted(glob.glob(f"{checkpoint_dir}/lightning_logs/*/checkpoints/*.ckpt"))
    # gather all checkpoint files from the directory created during the code
    # sorts in terms of the highest recall20 score 

    if not len(candidates):
        raise RuntimeError("Candidates not found.")

    best_score = 0
    best_checkpoint = None
    for item in candidates: # # item looks like: ".../epoch_02-step_000500-recall20_0.45.ckpt"
        tokens = pathlib.Path(item).stem.split("-")
        # pathlib.Path(item).stem removes the folder path and ".ckpt" extension
        # .split("-") breaks it into chunks: ["epoch_02", "step_000500", "recall20_0.45"]
        info = {}
        for tok in tokens:
            key, value = tok.split("_")
            # key="recall20", value="0.45"
            info[key] = value

        if float(info["recall20"]) >= best_score:
            best_checkpoint = item
            best_score = float(info["recall20"])
    return best_checkpoint
#note that the score is explicitly hard coded onto the filename from the script itself
# from inference_longformer_extractor.py:
"""
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        save_top_k=2,
        monitor="val/recall_20",
        mode="max",
        every_n_epochs=1,
        filename="epoch_{epoch:02d}-step_{step:06d}-recall20_{val/recall_20:.3f}", --> HERE
        auto_insert_metric_name=False,
    )
"""
#RECALL20 is the score that the model has decided to use

def parse_result(raw_dataset, predicts): #MERGER

    #predicts: dictionary returned by 
    # class KEYWORDEXTRACTOR in training; 
    # {"id": 123, "score": [...list of scores...]}
    # list_of_scores being the list of averaged probabilities computed in training (and more or less accepted by EVALUATION)
    
    
    # When trainer.predict finishes, it gives you a pile of results that look like this:
    # Prediction 1: "Document ID 0: Scores [-0.5, -2.1, -0.1]"
    # Prediction 2: "Document ID 1: Scores [-3.0, -0.2]"

    # The next script (zs_summarization.py) is dumb. It doesn't know how to run a neural network. It just reads a JSON file.
    
    
    raw_dataset = copy.deepcopy(raw_dataset) #input raw_dataset:original text and phrases (e.g., {"phrase": "The cat", "index": 0})
    
    # iterate through id's and its corresponding probabilities
    for pred_info in predicts:
        example_info = raw_dataset[pred_info["id"]]
        score = pred_info["score"]
        if len(score) > len(example_info["trunc_input_phrases"]): #check that something didn't break in the tokenizer
            raise RuntimeError("model prediction does not match with number of phrases.")
        example_info["input_kw_model"] = score

    return raw_dataset

#after running your data looks like:
"""
{
  "trunc_input": "The cat sat...",
  "trunc_input_phrases": [{"phrase": "The cat"}, {"phrase": "sat"}],
  "input_kw_model": [
      {"kw_index": 0, "score": -0.15}, 
      {"kw_index": 1, "score": -2.0}
  ]
}
"""


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser("Run longformer inference")
    parser.add_argument("--dataset_dir", required=True, type=str, help="directory of train and validation data.")
    parser.add_argument("--checkpoint_dir", required=True, type=str, help="directory of checkpoints.")
    parser.add_argument("--output_dir", required=True, type=str, help="directory to save predictions.")
    parser.add_argument(
        "--base_model", default="allenai/longformer-base-4096", type=str, help="Backbone pre-trained model."
    )

    args = parser.parse_args()

    #find best model by finding check point with highest recall20 value
    best_checkpoint = find_best_checkpoint(str(pathlib.Path(args.checkpoint_dir).expanduser()))
    logging.info(f"Using f{best_checkpoint}")
    # reload the model with the weights which found the best keywords/the best importance
    model = KeywordExtractorClf.load_from_checkpoint(best_checkpoint, base_model="allenai/longformer-base-4096")

    #prepares hardware
    trainer = pl.Trainer(devices=1, accelerator="gpu")

    dataset_dir = pathlib.Path(args.dataset_dir).expanduser()
    output_dir = pathlib.Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_class = KWDatasetContext

    #inference loop --> very similar to KWDATASET CONTEXT loop
    for split in ["validation", "test"]:
        dataset = dataset_class(
            dataset_filename=str(dataset_dir.joinpath(f"{split}.jsonl")),
            base_model=args.base_model,
            example_kw_hit_threshold=0, # DIFFERENCE--> in training we threw away documents with no keyphrases
            # here we have to produce an output even for unimportant documents
            hide_gt=True, #DIFFERENCE --> masks the labels; it still creates the structure (the -100 masks for gaps)
            # but relies 100% on the model to predict what is salient
        )

        # running the prediction with the new model (the best one found yet)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
        predicts = trainer.predict(model, dataloaders=dataloader)

        dataset_with_prediction = parse_result(dataset.raw_dataset, predicts) # --> returns dataset with phrasee + predictions encoded together
        # so the summarizers simply has to read these and summarize, no need to run a LLM
        # and saves it as .json file
        with jsonlines.open(str(output_dir.joinpath(f"{split}.jsonl")), "w") as f:
            f.write_all(dataset_with_prediction)


if __name__ == "__main__":
    main()
