from transformers import pipeline
import torch
import tqdm
import os
import pandas as pd

def generate_output(pipe, concept, num_sentences=10):
    """
    Generate diverse sentences describing an image using a language model pipeline.
    Args:
        pipe (pipeline): The text generation pipeline.
        concept (str): The visual concept present in the image to describe.
        num_sentences (int): Number of diverse sentences to generate.
    Returns:
        str: The generated sentences as a single string.
    """

    messages = [
        {"role": "system", "content": "Your task is to generate  diverse sentences that could describe an image. Answer with only the sentences using the following template: An image of {content 1} \n An image of {content 2} \n..."},
        {"role": "user", "content": f"Generate {num_sentences} diverse sentences. The content of the image must be related to '{concept}'"},
    ]

    terminators = [
        pipe.tokenizer.eos_token_id,
        pipe.tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]

    with torch.no_grad():
        outputs = pipe(
            messages,
            max_new_tokens=256,
            eos_token_id=terminators,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
        )
    assistant_response = outputs[0]["generated_text"][-1]["content"]
    return assistant_response

def filter_output(response):
    lines = response.split("\n")
    filtered_lines = []
    prefix = "An image of "
    for line in lines:
        if prefix in line:
            filtered_line = line[+len(prefix):]
            filtered_lines.append(filtered_line)
    return filtered_lines

def write_output(filtered_response, filename, content):
    with open(filename, "a") as f:
        f.write(f"#{content}\n")
        for line in filtered_response:
            f.write(line + "\n")

def filter_concepts(filename):
    all_concepts = pd.read_csv("dict.csv").iloc[:, 1].to_list()
    print(all_concepts)
    processed_concepts = []
    with open(filename, "r") as f:
        lines = f.readlines()
        for line in lines:
            if line.startswith("#"):
                processed_concepts.append(line[1:].strip())
    return [concept for concept in all_concepts if concept not in processed_concepts]


def generate_contents(n_sentences=10):
    """
    Generate contents based on visual concepts using a language model.
    This function reads a file containing visual concepts, generates diverse sentences for each concept,
    and writes the results back to the file. If the file does not exist, it creates a new one.
    Args:
        n_sentences (int): Number of diverse sentences to generate for each concept.
    """

    model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
    pipe = pipeline(
        "text-generation",
        model=model_id,
        model_kwargs={"torch_dtype": torch.bfloat16},
        device="cuda",
    )
    filename = "contents.txt"
    # if file does not exist, create a file named filename
    if not os.path.exists(filename):
        with open(filename, "w") as f:
            f.write("")
    concepts_to_process = filter_concepts(filename)
    print(f"{len(concepts_to_process)} concepts to process")
    for concept in tqdm.tqdm(concepts_to_process, desc="Processing concepts"):
        tqdm.tqdm.write(f"Processing {concept}")
        response = generate_output(pipe, concept, n_sentences)
        filtered_response = filter_output(response)
        write_output(filtered_response, filename, concept)

if __name__ == "__main__":
    # Example usage
    generate_contents("contents.txt", 10)
    print("Caption generation completed.")