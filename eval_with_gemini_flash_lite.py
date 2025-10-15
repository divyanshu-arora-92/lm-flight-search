import time
import os
import json
from google import genai
from google.genai import types

import prompts


def generate(user_input, client):
    """
    Generate a response using Google's Gemini model.

    Args:
        user_input (str): The user's input prompt
        client: The GenAI client instance

    Returns:
        tuple: (response_text, input_tokens, output_tokens, total_tokens)
    """
    # Configure the model to use
    model = "gemini-flash-lite-latest"

    # Structure the user input as a Content object for the API
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_input)]
        ),
    ]

    # Configure generation settings with chain-of-thought prompt
    # thinking_budget=0 disables extended thinking mode
    generate_content_config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        system_instruction=[prompts.gemini_cot_prompt()]
    )

    # Generate the response from the model
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=generate_content_config
    )

    # Extract token usage metrics from the response
    input_tokens = response.usage_metadata.prompt_token_count
    output_tokens = response.usage_metadata.candidates_token_count
    total_tokens = response.usage_metadata.total_token_count

    return response.text, input_tokens, output_tokens, total_tokens


def run_eval(input_path, output_path):
    # Initialize the GenAI client with API key from environment variable
    client = genai.Client(api_key=os.getenv('OPENAI_API_KEY'))

    # List to store processed data with model responses
    new_data = []

    with open(input_path, 'r') as file:
        lines = file.readlines()
        data = [json.loads(line) for line in lines]

    for _each in data:
        prompt = _each['prompt']

        try:
            # Attempt to generate response and measure time
            start_time = time.time()
            output, input_tokens, output_tokens, total_tokens = generate(
                user_input=prompt,
                client=client
            )
            response_time = round(time.time() - start_time, 2)

        except Exception:
            # If request fails, wait 2 seconds and retry once
            time.sleep(2)
            start_time = time.time()
            output, input_tokens, output_tokens, total_tokens = generate(
                user_input=prompt,
                client=client
            )
            response_time = round(time.time() - start_time, 2)

        # Add model response and metrics to the original data
        _each['gemini_output'] = {
            'response': output,
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'total_tokens': total_tokens,
            'response_time': response_time
        }

        new_data.append(_each)

        # Write updated data to output file after each successful request
        # This ensures progress is saved even if the script crashes
        with open(output_path, 'w', encoding='utf-8') as f:
            for record in new_data:
                json.dump(record, f, ensure_ascii=False)
                f.write('\n')
