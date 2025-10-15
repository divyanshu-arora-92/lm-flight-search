import time
import json
import re
import torch
from unsloth import FastLanguageModel
from prompts import llama_fine_tuned_prompt

def load_model(model_name, load_in_4bit):
    start_time = time.time()
    _model, _tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    print(f"Model loaded in {time.time() - start_time} seconds")
    return _model, _tokenizer

model, tokenizer = load_model("divyanshuarora-92/llama-3.1-8b-instruct-flight-search-merged", load_in_4bit=False)
FastLanguageModel.for_inference(model) # Enable native 2x faster inference


def build_prompt(user_input):
    return f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{llama_fine_tuned_prompt()}
<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_input}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""


def eval_prompts(user_input):
    formatted_test = build_prompt(user_input)
    inputs = tokenizer([formatted_test], return_tensors="pt").to("cuda")
    input_len = inputs.input_ids.shape[-1]
    with torch.no_grad():
      outputs = model.generate(
        **inputs,
        max_new_tokens=400,
        do_sample=False,
    )
    new_tokens = outputs[0][input_len:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Clean up any trailing <|eot_id|> or other leftovers
    response = re.sub(r"<\|.*?\|>", "", response).strip()
    return(response)


def run_eval(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as infile, open(output_path, 'w', encoding='utf-8') as outfile:
        for line_num, line in enumerate(infile, 1):
            try:
                # Parse the JSON line
                data = json.loads(line.strip())

                # Extract the prompt
                prompt = data.get('prompt', '')

                print(f"processing - {prompt}")

                # Run evaluation and time it
                start_time = time.time()
                model_response = eval_prompts(user_input=prompt)
                end_time = time.time()

                # Calculate response time in seconds (rounded to 2 decimal places)
                response_time = round(end_time - start_time, 2)
                print(f"Response Time: {response_time} seconds")

                # Add model response and response time to the data
                data['model_response'] = model_response
                data['response_time_seconds'] = response_time

                # Write to output file
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')

                print(f"Processed {line_num} lines...")

            except json.JSONDecodeError as e:
                print(f"Error parsing JSON on line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                continue

    print(f"Evaluation complete. Output saved to {output_path}")