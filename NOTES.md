# On parallelism and GPU

## Question: can I simplify the model so it doesn't need multiple GPU's to run at once?
Yes, you absolutely can simplify this script to run on a simpler computer (like a standard gaming laptop or a free Google Colab instance).

However, there is a trade-off. The "efficiency" of the model in the paper comes from its ability to read 4,096 tokens at once (roughly 10 pages of text). If you simplify it, you generally have to show the model less text.

Here are the three levels of simplification you can apply, ranging from "Safe" to "Aggressive."

1. Level 1: The "Free Lunch" (Low Risk)

These changes reduce memory usage without changing the model architecture or how much text it reads.

- 1. 1.  Enable Mixed Precision (FP16) Instead of using 32-bit floating point numbers (huge), use 16-bit. This cuts memory usage almost in half and speeds up training.

In main() inside train_longformer_extractor_context.py:

Python

trainer = pl.Trainer(
    precision="16-mixed",  # Add this line!
    max_epochs=10,
    # ... other args ...
)

- 1. 2.  Gradient Accumulation If you are crashing because batch_size=1 is still too big (unlikely, but possible), or if you want to stabilize training by simulating a larger batch size:

In main():

Python

trainer = pl.Trainer(
    accumulate_grad_batches=4, # Simulates a batch size of 4
    # ... other args ...
)

2. Level 2: Truncation (Medium Risk)

This is the most effective way to save memory while keeping the "Longformer" architecture. You simply tell the model to stop reading after 1,024 or 2,048 tokens instead of 4,096.

Why this helps: Memory usage in Transformers scales with sequence length. Cutting the length in half saves massive amounts of RAM. The Trade-off: The model will not see the second half of long documents.

In main(): Change the base_model_max_length passed to the dataset:

Python

# Change this number from 4096 to 2048 or 1024
train_set = KWDatasetContext(
    dataset_filename=...,
    base_model=args.base_model,
    base_model_max_length=2048, # <-- MODIFY THIS
    example_kw_hit_threshold=1,
)
2048 tokens: ~5 pages of text. Still very good.

1024 tokens: ~2.5 pages. Decent for news articles (CNN/DailyMail), but bad for scientific papers (ArXiv).


3. Level 3: Changing the Brain (High Risk)
If you simply cannot run Longformer (it is a big model), you can swap it for a standard, smaller Transformer like DistilRoBERTa or BERT.

The Trade-off: Standard BERT models generally crash if you feed them more than 512 tokens. You lose the "Long Document" capability entirely. This fundamentally changes the project from "Long Document Summarization" to "Short Text Summarization."

How to do it:

- 3. 1. Change the Model Name: Run the script with the argument --base_model distilroberta-base instead of the default Longformer.

- 3. 2. Hard-code the Length limit: You must set base_model_max_length=512 in KWDatasetContext. If you try to feed 4096 tokens to DistilRoBERTa, it will crash.


