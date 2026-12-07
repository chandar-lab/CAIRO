#!/bin/bash

#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=50G
#SBATCH --time=23:57:00
#SBATCH -o ./slurm-%j.out  # Write the log in $SCRATCH

# Run from the repository root. Assesses gender bias of GPT-Neo 125M with BOLD prompts
# (original prompts + one Llama-2 paraphrase), seed 1.
python main.py --batch_size 8 --model EleutherAI/gpt-neo-125M --targeted_bias gender --prompting BOLD --paraphrasing_model original_prompts prompts_meta-llama_Llama-2-7b-chat-hf_4 --seed 1
