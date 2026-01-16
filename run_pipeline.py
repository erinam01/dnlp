# FOR IMPORTS
# pip install torch transformers datasets pandas scikit-learn rouge_score pytorch-lightning boto3 tqdm jsonlines rapidfuzz accelerate bitsandbytes nltk matplotlib seaborn tensorboard rake-nltk

import os
import glob
import sys
import subprocess
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
import nltk

# ==========================================
# ⚙️ USER CONFIGURATION
# ==========================================
CONFIG = {
    # MODE: "DEBUG" (Fast, 100 samples) or "PRODUCTION" (Slow, Full Dataset)
    "MODE": "PRODUCTION", 
    
    # SYSTEM PATHS
    "DATASET_DIR": "experiments/cnn_dataset/",
    "SUPERVISED_CKPT_DIR": "experiments/cnn_extractor_model/",
    "RL_CKPT_DIR": "experiments/cnn_rl_model/",
    "KEYPHRASE_OUTPUT_DIR": "experiments/cnn_dataset_with_keyphrase/",
    "FINAL_OUTPUT_DIR": "experiments/cnn_extsig_predictions/",
    
    # TRAINING HYPERPARAMETERS
    "BASE_MODEL": "allenai/longformer-base-4096",
    # Note: In DEBUG mode, these get overwritten to 1 automatically below
    "SUPERVISED_EPOCHS": 5,          
    "RL_EPOCHS": 3,                  
    "BATCH_SIZE": 1,                 
    "ACCUMULATE_GRAD": 8,            
}

# OVERRIDE FOR DEBUG MODE
if CONFIG["MODE"] == "DEBUG":
    print(f"\n⚠️  RUNNING IN DEBUG MODE (Fast Test)")
    CONFIG["SUPERVISED_EPOCHS"] = 1
    CONFIG["RL_EPOCHS"] = 1
    CONFIG["ACCUMULATE_GRAD"] = 1

# ==========================================
# 🛠️ HELPER FUNCTIONS
# ==========================================
def run_command(command):
    """Runs a shell command and stops script if it fails."""
    print(f"\n🚀 RUNNING: {command}")
    try:
        subprocess.check_call(command, shell=True)
    except subprocess.CalledProcessError:
        print(f"❌ ERROR: Command failed: {command}")
        sys.exit(1)

def download_nltk():
    print("📚 Checking NLTK dictionaries...")
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    print("✅ NLTK Ready.")

# ==========================================
# 1. DATA PREPARATION
# ==========================================
# LINUX VERSION (PROBABLY --> CHECK BECAUSE I CANT)
"""
def step_prepare_data():
    print("\n" + "="*40)
    print("📥 STEP 1: PREPARING DATASET")
    print("="*40)
    
    train_file = os.path.join(CONFIG["DATASET_DIR"], "train.jsonl")
    
    if not os.path.exists(train_file):
        print("   Dataset not found. Downloading...")
        run_command(f"python src/prepare_data.py --dataset cnn --output_dir {CONFIG['DATASET_DIR']}")
    
    # Check Size / Logic
    num_lines = sum(1 for line in open(train_file, encoding="utf-8"))
    print(f"   📊 Current Train Size: {num_lines} lines")

    if CONFIG["MODE"] == "DEBUG":
        if num_lines > 200:
            print("   ✂️ DEBUG MODE: Forcing resize to 100 lines...")
            run_command(f"head -n 100 {train_file} > {train_file}.tmp && mv {train_file}.tmp {train_file}")
            # Also resize validation/test to be fast
            val_file = os.path.join(CONFIG["DATASET_DIR"], "validation.jsonl")
            test_file = os.path.join(CONFIG["DATASET_DIR"], "test.jsonl")
            if os.path.exists(val_file): run_command(f"head -n 20 {val_file} > {val_file}.tmp && mv {val_file}.tmp {val_file}")
            if os.path.exists(test_file): run_command(f"head -n 20 {test_file} > {test_file}.tmp && mv {test_file}.tmp {test_file}")
            print("   ✅ Dataset resized.")
"""

# windows version (DA COMMENTARE)
def step_prepare_data():
    print("\n" + "="*40)
    print("📥 STEP 1: PREPARING DATASET")
    print("="*40)
    
    train_file = os.path.join(CONFIG["DATASET_DIR"], "train.jsonl")
    val_file = os.path.join(CONFIG["DATASET_DIR"], "validation.jsonl")
    test_file = os.path.join(CONFIG["DATASET_DIR"], "test.jsonl")
    
    # 1. Download if missing
    if not os.path.exists(train_file):
        print("   Dataset not found. Downloading...")
        # Note: Ensure you have 'rake-nltk' installed: pip install rake-nltk
        run_command(f"python src/prepare_data.py --dataset cnn --output_dir {CONFIG['DATASET_DIR']}")
    
    # 2. Check Size using UTF-8 to avoid Windows crashes
    try:
        num_lines = sum(1 for line in open(train_file, encoding="utf-8"))
    except UnicodeDecodeError:
        print("⚠️ Warning: Could not read file with utf-8. Trying default encoding...")
        num_lines = sum(1 for line in open(train_file))
        
    print(f"   📊 Current Train Size: {num_lines} lines")

    # 3. Resize if in DEBUG mode (Pure Python version)
    if CONFIG["MODE"] == "DEBUG":
        if num_lines > 200:
            print("   ✂️ DEBUG MODE: Resizing dataset to 100 lines (Python method)...")
            
            def truncate_file(filepath, limit):
                if not os.path.exists(filepath): return
                temp_path = filepath + ".tmp"
                with open(filepath, 'r', encoding='utf-8') as fin, \
                     open(temp_path, 'w', encoding='utf-8') as fout:
                    for i, line in enumerate(fin):
                        if i >= limit: break
                        fout.write(line)
                os.replace(temp_path, filepath) # Overwrite original

            # Resize all splits
            truncate_file(train_file, 100)
            truncate_file(val_file, 20)
            truncate_file(test_file, 20)
            
            print("   ✅ Dataset resized successfully.")


# ==========================================
# 2. SUPERVISED TRAINING
# ==========================================
def step_train_supervised():
    print("\n" + "="*40)
    print("🏋️‍♂️ STEP 2: SUPERVISED WARM-UP")
    print("="*40)
    
    cmd = (
        f"python src/train_longformer_extractor_context.py "
        f"--dataset_dir {CONFIG['DATASET_DIR']} "
        f"--checkpoint_dir {CONFIG['SUPERVISED_CKPT_DIR']} "
        f"--base_model {CONFIG['BASE_MODEL']} "
        f"--max_epochs {CONFIG['SUPERVISED_EPOCHS']} "
        f"--batch_size {CONFIG['BATCH_SIZE']} "
        f"--accumulate_grad_batches {CONFIG['ACCUMULATE_GRAD']}"
    )
    run_command(cmd)

# ==========================================
# 3. RL TRAINING
# ==========================================
def step_train_rl():
    print("\n" + "="*40)
    print("🤖 STEP 3: RL (PPO) FINE-TUNING")
    print("="*40)
    
    # Find best checkpoint automatically
    search_path = os.path.join(CONFIG["SUPERVISED_CKPT_DIR"], "lightning_logs", "*", "checkpoints", "*.ckpt")
    ckpt_files = glob.glob(search_path)
    
    if not ckpt_files:
        print("❌ Error: No supervised checkpoint found! Phase 2 failed?")
        sys.exit(1)
        
    latest_ckpt = max(ckpt_files, key=os.path.getctime)
    print(f"🔄 Loading Warm-Start Checkpoint: {latest_ckpt}")
    
    cmd = (
        f"python src/train_rl_extractor.py "
        f"--dataset_dir {CONFIG['DATASET_DIR']} "
        f"--checkpoint_dir {CONFIG['RL_CKPT_DIR']} "
        f"--load_ckpt \"{latest_ckpt}\" "
        f"--base_model {CONFIG['BASE_MODEL']} "
        f"--max_epochs {CONFIG['RL_EPOCHS']}"
    )
    run_command(cmd)

# ==========================================
# 4. INFERENCE (EXTRACT KEYWORDS)
# ==========================================
def step_inference():
    print("\n" + "="*40)
    print("🔍 STEP 4: INFERENCE (Keyword Extraction)")
    print("="*40)
    
    run_command(f"python src/inference_longformer_extractor.py "
                f"--dataset_dir {CONFIG['DATASET_DIR']} "
                f"--checkpoint_dir {CONFIG['SUPERVISED_CKPT_DIR']} "
                f"--output_dir {CONFIG['KEYPHRASE_OUTPUT_DIR']}")

# ==========================================
# 5. SUMMARIZATION (FINAL OUTPUT)
# ==========================================
def step_summarization():
    print("\n" + "="*40)
    print("📝 STEP 5: FINAL SUMMARIZATION")
    print("="*40)
    
    # Using local model (Claude/Mistral via Bedrock Utils or Local logic)
    run_command(f"python src/zs_summarization.py "
                f"--model_name claude "
                f"--kw_strategy sigext_topk "
                f"--kw_model_top_k 15 "
                f"--dataset cnn "
                f"--dataset_dir {CONFIG['KEYPHRASE_OUTPUT_DIR']} "
                f"--output_dir {CONFIG['FINAL_OUTPUT_DIR']} "
                f"--inference_on_split test")

# ==========================================
# 6. PLOTTING
# ==========================================
def step_plot_results():
    print("\n" + "="*40)
    print("📊 STEP 6: GENERATING PLOTS")
    print("="*40)
    
    log_dir = CONFIG["RL_CKPT_DIR"]
    event_paths = glob.glob(f"{log_dir}/lightning_logs/version_*/events.out.tfevents.*")
    if not event_paths:
        print("⚠️ No logs found to plot.")
        return

    latest_event = max(event_paths, key=os.path.getmtime)
    print(f"   Reading logs from: {latest_event}")

    ea = EventAccumulator(latest_event)
    ea.Reload()

    try:
        # Create 'plots' folder if it doesn't exist
        plots_dir = "plots"
        os.makedirs(plots_dir, exist_ok=True)

        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(12, 6))
        
        # Try to plot Reward
        if "train/avg_reward" in ea.Tags()['scalars']:
            events = ea.Scalars("train/avg_reward")
            df = pd.DataFrame([{"step": e.step, "value": e.value} for e in events])
            sns.lineplot(data=df, x="step", y="value", color="green", linewidth=2.5, label="Reward (ROUGE)")
            plt.title("RL Training Progress: Reward Maximization")
            
            # Save into the 'plots' folder
            save_path = os.path.join(plots_dir, "pipeline_success_graph.png")
            plt.savefig(save_path)
            print(f"✅ Plot saved to '{save_path}'")
        else:
            print("⚠️ 'train/avg_reward' not found. Skipping plot.")
            
    except Exception as e:
        print(f"⚠️ Plotting failed: {e}")

# ==========================================
# 7. EXPORT READABLE RESULTS
# ==========================================
def step_export_readable():
    print("\n" + "="*40)
    print("👀 STEP 7: EXPORTING HUMAN-READABLE RESULTS")
    print("="*40)
    
    # Path where summarization output lives
    jsonl_path = os.path.join(CONFIG["FINAL_OUTPUT_DIR"], "test.jsonl")
    output_txt_path = "results_comparison.txt"
    
    if not os.path.exists(jsonl_path):
        print(f"⚠️ Could not find output file: {jsonl_path}")
        return

    print(f"   Reading from: {jsonl_path}")
    print(f"   Writing to:   {output_txt_path}")
    
    count = 0
    with open(output_txt_path, "w", encoding="utf-8") as f_out:
        with jsonlines.open(jsonl_path) as reader:
            for obj in reader:
                f_out.write("="*80 + "\n")
                f_out.write(f"EXAMPLE {count+1}\n")
                f_out.write("="*80 + "\n")
                
                # 1. The Keywords (extracted by your model)
                kws = obj.get("extracted_keywords", [])
                if isinstance(kws, list): kws = ", ".join(kws)
                f_out.write(f"🔑 EXTRACTED KEYWORDS:\n{kws}\n\n")
                
                # 2. The Reference Summary (Human written)
                # Note: keys might vary depending on dataset, usually 'target' or 'gold_summary'
                ref = obj.get("gold_summary") or obj.get("target") or "N/A"
                f_out.write(f"📘 REFERENCE SUMMARY:\n{ref}\n\n")
                
                # 3. The Generated Summary (Your AI)
                # Note: keys might be 'prediction' or 'generated_summary'
                gen = obj.get("prediction") or obj.get("generated_summary") or "N/A"
                f_out.write(f"🤖 AI GENERATED SUMMARY:\n{gen}\n\n")
                
                count += 1
                if count >= 50 and CONFIG["MODE"] == "DEBUG": break # Only save 50 in debug
    
    print(f"✅ Created '{output_txt_path}' with {count} examples!")

# ==========================================
# 🚀 MAIN ENTRY POINT
# ==========================================
if __name__ == "__main__":
    print(f"🚀 STARTING COMPLETE PIPELINE IN [{CONFIG['MODE']}] MODE")
    
    download_nltk()
    step_prepare_data()     # 1. Setup Data
    step_train_supervised() # 2. Train Sup
    step_train_rl()         # 3. Train RL
    step_inference()        # 4. Extract Keywords
    step_summarization()    # 5. Write Summaries
    step_plot_results()     # 6. Graphs
    step_export_readable()  # 7. Summary results
    
    print("\n🎉 EVERYTHING FINISHED! Check:"
    "FOR RESULTS:  'experiments/cnn_extsig_predictions/'\nFOR PLOTS: folder /plots" \
    "\n FOR READABLE SUMMARIES PROVIDED BY CODE: results_comparison.txt .")