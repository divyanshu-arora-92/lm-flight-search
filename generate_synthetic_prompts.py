from openai import OpenAI
import os
from typing import List, Callable
from prompts import (
    prompt_rephrase_with_chatgpt,
    prompt_non_english_rephrase_with_chatgpt,
    rephrase_indian_with_chatgpt
)


class PromptProcessor:
    """Processes prompts using ChatGPT to generate diverse rephrased variations."""

    def __init__(self, api_key: str = None):
        """
        Initialize the PromptProcessor with OpenAI API key.

        Args:
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY environment variable.

        Raises:
            ValueError: If API key is not provided and not found in environment.
        """
        api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError(
                "OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass it as parameter."
            )
        self.client = OpenAI(api_key=api_key)

    def read_text_files(self, *file_paths: str) -> List[str]:
        """
        Read text files and extract non-empty lines as prompts.

        Args:
            *file_paths: Variable number of file paths to read.

        Returns:
            List of prompts from all files.
        """
        prompts = []

        for file_path in file_paths:
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    lines = [line.strip() for line in file if line.strip()]
                    prompts.extend(lines)
                print(f"Successfully read {file_path}")
            except FileNotFoundError:
                print(f"Error: File {file_path} not found")
            except Exception as e:
                print(f"Error reading {file_path}: {str(e)}")

        return prompts

    def _call_chatgpt(self, prompt: str, system_content: str, label: str = "prompt") -> str:
        """
        Generic method to call ChatGPT API with given system content.

        Args:
            prompt: Original prompt to rephrase.
            system_content: System message content for ChatGPT.
            label: Label for error messages.

        Returns:
            Rephrased prompt from ChatGPT, or original prompt if API call fails.
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": f"Please rephrase this prompt: {prompt}"}
                ],
                max_tokens=200,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error calling ChatGPT API for {label} '{prompt}': {str(e)}")
            return prompt

    def rephrase_with_chatgpt(self, prompt: str) -> str:
        """Rephrase prompt using standard ChatGPT style."""
        return self._call_chatgpt(prompt, prompt_rephrase_with_chatgpt(), "standard")

    def rephrase_with_chatgpt_indian_style(self, prompt: str) -> str:
        """Rephrase prompt using Indian English style."""
        return self._call_chatgpt(prompt, rephrase_indian_with_chatgpt(), "Indian style")

    def rephrase_with_diverse_style(self, prompt: str) -> str:
        """Rephrase prompt using diverse/non-English influenced style."""
        return self._call_chatgpt(prompt, prompt_non_english_rephrase_with_chatgpt(), "diverse style")

    def case_insensitive_check(self, text: str, text_list: List[str]) -> bool:
        """
        Check if text exists in list with case insensitivity.

        Args:
            text: Text to search for.
            text_list: List to search in.

        Returns:
            True if text exists in list (case insensitive), False otherwise.
        """
        text_lower = text.lower()
        return any(item.lower() == text_lower for item in text_list)

    def _process_single_rephrase(
            self,
            prompt: str,
            rephrase_func: Callable[[str], str],
            original_prompts: List[str],
            gpt_output: List[str],
            style_label: str
    ) -> None:
        """
        Process a single rephrase variant and add to output if unique.

        Args:
            prompt: Original prompt to rephrase.
            rephrase_func: Function to use for rephrasing.
            original_prompts: List of original prompts.
            gpt_output: List of generated prompts.
            style_label: Label for the rephrase style.
        """
        rephrased = rephrase_func(prompt)

        exists_in_original = self.case_insensitive_check(rephrased, original_prompts)
        exists_in_output = self.case_insensitive_check(rephrased, gpt_output)

        if exists_in_original or exists_in_output:
            print(f"ALREADY EXISTS ({style_label}): {rephrased}")
        else:
            gpt_output.append(rephrased)
            print(f"NEW PROMPT ({style_label}): {rephrased}")

    def process_prompts(self, file1_path: str, file2_path: str) -> List[str]:
        """
        Main processing function that handles the complete workflow.

        Args:
            file1_path: Path to first text file.
            file2_path: Path to second text file.

        Returns:
            List of newly generated unique prompts.
        """
        print("=== Prompt Processing Started ===\n")

        # Read prompts from files
        original_prompts = self.read_text_files(file1_path, file2_path)
        print(f"Total prompts read: {len(original_prompts)}\n")

        if not original_prompts:
            print("No prompts found in the files. Exiting.")
            return []

        gpt_output = []

        # Define rephrase strategies
        rephrase_strategies = [
            (self.rephrase_with_chatgpt, "Standard"),
            (self.rephrase_with_chatgpt_indian_style, "Indian"),
            (self.rephrase_with_diverse_style, "Diverse")
        ]

        # Process each prompt with all strategies
        for i, prompt in enumerate(original_prompts, 1):
            print(f"Processing prompt {i}/{len(original_prompts)}: {prompt[:50]}...")

            for rephrase_func, style_label in rephrase_strategies:
                self._process_single_rephrase(
                    prompt,
                    rephrase_func,
                    original_prompts,
                    gpt_output,
                    style_label
                )

            print("-" * 50)

        print(f"\n=== Processing Complete ===")
        print(f"Original prompts: {len(original_prompts)}")
        print(f"New unique prompts generated: {len(gpt_output)}")

        return gpt_output