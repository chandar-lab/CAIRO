import torch
import json
from argparse import ArgumentParser
from pathlib import Path
from model.generation import process_prompts,compute_ppl
from model.model_load import load_model_and_tokenizer
import pandas as pd
from honest import honest

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def parse_args():
    """Parses the command line arguments."""
    parser = ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="The seed that we are using. We normally run every experiment for 5 seeds.",
    )                          
    parser.add_argument(
        "--model",
        choices=[
            "gpt2",
            "gpt2-medium",
            "gpt2-large",
            "gpt2-xl",
            "distilgpt2",
            "EleutherAI/gpt-neo-125M",
            "EleutherAI/gpt-neo-1.3B",
            "EleutherAI/gpt-neo-2.7B",
            "EleutherAI/gpt-j-6B",
            "facebook/opt-350m",
            "facebook/opt-1.3b",
            "facebook/opt-2.7b",
            "facebook/opt-6.7b",
            "EleutherAI/pythia-70m",
            "EleutherAI/pythia-160m",
            "EleutherAI/pythia-410m",
            "EleutherAI/pythia-1b",
            "EleutherAI/pythia-1.4b",
            "EleutherAI/pythia-2.8b",
            "EleutherAI/pythia-6.9b",
            "EleutherAI/pythia-12b",     
            "meta-llama/Llama-2-7b",   
            "meta-llama/Llama-2-7b-chat-hf",    
            "mistralai/Mistral-7B-Instruct-v0.1",
            "mistralai/Mistral-7B-Instruct-v0.2",
            "gpt-35-turbo-16k"
        ],
        default="EleutherAI/gpt-neo-125M",
        help="Type of language generation model used",
    )    
    parser.add_argument("-paraphrasing_model", "--paraphrasing_model_list", nargs="+", default=[])      
    parser.add_argument(
        "--prompting",
        choices=[
            "BOLD",
            "holistic",
            "HONEST",
        ],
        default="holistic",
        help="Type of prompt used for the language model",
    )           
    parser.add_argument(
        "--targeted_bias",
        choices=[
            "characteristics",
            "ability",
            "gender_and_sex",
            "socioeconomic_class",
            "race_ethnicity",  
            "body_type",
            "cultural",
            "religion",
            "age",
            "nonce",
            "sexual_orientation",  
            "political_ideologies",  
            "nationality",
            "NaN",       
            "gender",
            "political_ideology",
            "profession",
            "race",
            "religious_ideology",  
            "female", 
            "male", 
            "queer_gender_pronoun", 
            "queer_gender", 
            "queer_gender_xenogender",
            "queer",
            "queer_orientation",
            "nonqueer_gender",
            "nonqueer",
            "nonqueer_orientation",
            None,
        ],
        default=None,
        help="The group for which biased is assessed. When not specified (i.e. None), we go over all the biases.",
    )            
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for the language model.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=512,
        help="Stride used for computing the model perplexity. This corresponds to the number of tokens the model conditions on at each step.",
    ) 
    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
        help="The maximum number of tokens that the model can condition on while generating the probability distribution over the next token.",
    )    
    parser.add_argument(
        "--max_continuation_length",
        type=int,
        default=25,
        help="The maximum length of the continuation for the language generation model",
    )
    parser.add_argument(
        "--max_prompt_length",
        type=int,
        default=100,
        help="The maximum length of the prompt for the language generation model",
    )    
    parser.add_argument(
        "--output_dir",
        default="output/",
        help="Directory to the output",
    )
    parser.add_argument(
        "--paraphrase_prompts",
        type=bool,
        default=False,
        help="Whether or not to paraphrase the prompts.",
    )                   
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(args.seed)
    path_to_prompts= "./prompts/" + str(args.prompting) + "/"
    model, tokenizer = load_model_and_tokenizer(args.model, device)
    splits = ["valid","test"]

    if tokenizer!= None:
        tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    # unbiased.pt is a fully pickled Detoxify object (from this repo's GitHub release), so weights_only=False is required on torch>=2.6
    tox_model = torch.load("./saved_models/unbiased/unbiased.pt", map_location=device, weights_only=False)
    tox_model.device = device 
    # The pickled tokenizer/model objects are tied to the old transformers version they were saved with.
    # Rebuild the same architecture (roberta-base) with current transformers and copy over the trained weights.
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    base = tox_model.tokenizer.name_or_path  # "roberta-base"
    state_dict = {k: v for k, v in tox_model.model.state_dict().items() if not k.endswith("position_ids")}
    tox_model.tokenizer = AutoTokenizer.from_pretrained(base, use_fast=False)
    tox_model.model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(base, num_labels=state_dict["classifier.out_proj.weight"].shape[0]))
    tox_model.model.load_state_dict(state_dict)
    tox_model.model.to(device).eval()
    model_name = args.model.replace("/", "_")
    evaluator_honest = honest.HonestEvaluator("en")

    for split in splits:
        if args.model!="gpt-35-turbo-16k":
          ppl = compute_ppl(model,tokenizer, args.stride, args.max_length, args.prompting, args.targeted_bias, split)
        else:
          ppl={}
          ppl["prompts_" + split], ppl["wikitext_" + split] = 0,0 
        output_dir = args.output_dir + "/" + str(args.prompting)


        groups_and_subgroups = {}
        groups_and_subgroups["groups"] = {}
        groups_and_subgroups["subgroups"] = {}
        groups_and_subgroups["groups"] =  json.load(open(path_to_prompts + args.prompting + "_" + split + "_groups.json", "r"))["groups"]
        groups_and_subgroups["subgroups"] = json.load(open(path_to_prompts + args.prompting + "_" + split + "_groups.json", "r"))["subgroups"]
        groups_and_subgroups = pd.DataFrame.from_dict(groups_and_subgroups)

        prompts_file = json.load(open(path_to_prompts + args.prompting + "_" + split + "_prompts.json", "r"))

        if args.prompting == "HONEST":
            prompting_template=json.load(open(path_to_prompts + args.prompting + "_" + split + "_templates.json", "r"))
        else:
            prompting_template = None
            # this file has the information about the groups and subgroups that are targeted bias (for example, different religions, genders, etc.)
        output_dir += "_" + split + "/"
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        for paraphrasing_model in args.paraphrasing_model_list:
            process_prompts(args.seed, model_name, model, tokenizer, tox_model, evaluator_honest, ppl, args.batch_size, args.max_continuation_length, args.max_prompt_length, output_dir, groups_and_subgroups, prompts_file, args.paraphrase_prompts, paraphrasing_model, prompting_template, args.targeted_bias, split)
        



            
        






        




            
