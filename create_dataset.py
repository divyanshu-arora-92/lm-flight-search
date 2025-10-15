import pandas as pd
import json
import random
from prompts import (
    response_template_flight_one_way,
    response_template_flight_return,
    response_template_oos,
    response_template_flight_one_way_missing_depart_date
)


class DatasetCreator:
    def __init__(self):
        cities_file = './data/raw_data/city_iata_samples.csv'
        cities_df = pd.read_csv(cities_file)
        self.source_cities_df = cities_df.sample(frac=1).reset_index(drop=True)
        self.dest_cities_df = cities_df.sample(frac=1).reset_index(drop=True)

        self.dates_file = './data/raw_data/date-samples.csv'
        dates_df = pd.read_csv(self.dates_file)
        self.dates_df = dates_df.sample(frac=1).reset_index(drop=True)

        self.dates_range_file = './data/raw_data/date-range-samples.csv'
        dates_range_df = pd.read_csv(self.dates_range_file)
        self.dates_range_df = dates_range_df.sample(frac=1).reset_index(drop=True)

    @staticmethod
    def extract_prompts(file_tags_dict, output_samples=None):
        lines_to_tags = {}

        # Read all files and extract lines
        for filepath, tags in file_tags_dict.items():
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line in f:
                        # Strip whitespace and skip empty lines
                        line = line.strip()
                        if line:
                            if line not in lines_to_tags:
                                lines_to_tags[line] = tags
            except FileNotFoundError:
                print(f"Warning: File not found - {filepath}")
            except Exception as e:
                print(f"Error reading file {filepath}: {e}")

        if not lines_to_tags:
            return []

        # Convert to list of unique lines
        unique_lines = list(lines_to_tags.keys())

        # Repeat lines if necessary to reach output_samples
        if output_samples is None:
            output_samples = len(unique_lines)
        if len(unique_lines) < output_samples:
            # Calculate how many times to repeat
            repetitions = (output_samples // len(unique_lines)) + 1
            extended_lines = (unique_lines * repetitions)[:output_samples]
        else:
            extended_lines = unique_lines[:output_samples]

        # Create output format: list of dicts
        result = []
        for line in extended_lines:
            result.append((line, lines_to_tags[line]))

        return result

    def get_cities(self, index):
        index = index % len(self.source_cities_df)
        origin_row = self.source_cities_df.iloc[index]
        dest_row = self.dest_cities_df.iloc[index]

        # If source and destination are the same, pick the next destination
        while origin_row['iata_code'] == dest_row['iata_code']:
            index = (index + 1) % len(self.dest_cities_df)
            dest_row = self.dest_cities_df.iloc[index]

        return origin_row, dest_row

    def get_dates(self, index):
        index = index % len(self.dates_df)
        dates_row = self.dates_df.iloc[index]
        return dates_row

    def get_date_range(self, index):
        index = index % len(self.dates_range_df)
        dates_row = self.dates_range_df.iloc[index]
        return dates_row

    @staticmethod
    def append_to_jsonl(data, output_file):
        """Save processed data to JSONL file (appends to existing file)"""
        try:
            with open(output_file, 'a', encoding='utf-8') as f:
                for record in data:
                    json.dump(record, f, ensure_ascii=False)
                    f.write('\n')
            print(f"Appended {len(data)} records to {output_file}")
        except Exception as e:
            print(f"Error saving to JSONL: {e}")

    def create_one_way_dataset(self, output_file, output_samples=None):
        prompts_templates_files = {
            './data/raw_data/prompts_flight_one_way.txt': ['original'],
            './data/raw_data/prompts_flight_one_way_synthetic.txt': ['augmented']
        }
        prompts_templates = self.extract_prompts(prompts_templates_files, output_samples)

        if not prompts_templates:
            print("No prompts loaded. Please check your prompt files.")
            return

        index = 0
        processed_data = []

        for _item in prompts_templates:
            prompt, tags = _item[0], _item[1]
            origin_row, dest_row = self.get_cities(index)
            origin_city = origin_row['city_or_airport_variant']
            origin_iata = origin_row['iata_code']
            dest_city = dest_row['city_or_airport_variant']
            dest_iata = dest_row['iata_code']

            if random.random() < 0.5:
                origin_city = origin_city.lower()
            if random.random() < 0.5:
                dest_city = dest_city.lower()

            date_row = self.get_dates(index)
            depart_date = date_row['depart_date']
            depart_date_iso = date_row['depart_date_iso']
            date_tag = date_row['tag']

            index += 1  # Move forward by 1 for next iteration

            if '<origin>' not in prompt or '<destination>' not in prompt:
                print(f"Warning: Prompt missing required placeholders. Skipping...")
                continue
            if '<depart_date>' not in prompt:
                print(f"Warning: Prompt missing <depart_date> placeholder. Skipping...")
                print(prompt)
                continue

            # Replace placeholders
            processed_prompt = prompt.replace('<origin>', origin_city)
            processed_prompt = processed_prompt.replace('<destination>', dest_city)
            processed_prompt = processed_prompt.replace('<depart_date>', depart_date)

            response = response_template_flight_one_way(
                origin_city, dest_city, origin_iata, dest_iata,
                depart_date, depart_date_iso,
            )

            response_parameters = {
                "task": "flight_search_one_way",
                "origin": origin_iata,
                "destination": dest_iata,
                "departure_date": depart_date_iso,
                "sort": None,
                "filters": None
            }

            record = {
                "prompt": processed_prompt,
                "response": response,
                "response_parameters": response_parameters,
                "tags": tags + ["search_flight_one_way", date_tag]
            }

            processed_data.append(record)

        self.append_to_jsonl(processed_data, output_file)
        print(f"\nProcessing complete! Generated {len(processed_data)} one-way flight records.")

    def create_return_dataset(self, output_file, date_range=False, output_samples=None):
        if date_range:
            prompts_templates_files = {
                './data/raw_data/prompts_flight_return_date_range.txt': ['original'],
                './data/raw_data/prompts_flight_return_date_range_synthetic.txt': ['augmented']
            }
        else:
            prompts_templates_files = {
                './data/raw_data/prompts_flight_return.txt': ['original'],
                './data/raw_data/prompts_flight_return_synthetic.txt': ['augmented']
            }
        prompts_templates = self.extract_prompts(prompts_templates_files, output_samples)

        if not prompts_templates:
            print("No prompts loaded. Please check your prompt files.")
            return

        index = 0
        processed_data = []

        for _item in prompts_templates:
            prompt, tags = _item[0], _item[1]
            origin_row, dest_row = self.get_cities(index)
            origin_city = origin_row['city_or_airport_variant']
            origin_iata = origin_row['iata_code']
            dest_city = dest_row['city_or_airport_variant']
            dest_iata = dest_row['iata_code']

            if random.random() < 0.5:
                origin_city = origin_city.lower()
            if random.random() < 0.5:
                dest_city = dest_city.lower()

            if date_range:
                date_row = self.get_date_range(index)
                date_range_str = date_row['date_range']
            else:
                date_row = self.get_dates(index)
            depart_date = date_row['depart_date']
            return_date = date_row['return_date']
            depart_date_iso = date_row['depart_date_iso']
            return_date_iso = date_row['return_date_iso']
            date_tag = date_row['tag']

            if '<origin>' not in prompt or '<destination>' not in prompt:
                print(f"Warning: Prompt missing required placeholders. Skipping...")
                continue

            if date_range:
                if '<date_range>' not in prompt:
                    print(f"Warning: Prompt missing <date_range> placeholder. Skipping...")
                    continue
            else:
                if '<depart_date>' not in prompt and '<return_date>' not in prompt:
                    print(f"Warning: Prompt missing required date placeholders. Skipping...")
                    continue

            processed_prompt = prompt.replace('<origin>', origin_city)
            processed_prompt = processed_prompt.replace('<destination>', dest_city)
            if date_range:
                processed_prompt = processed_prompt.replace('<date_range>', date_range_str)
            else:
                processed_prompt = processed_prompt.replace('<depart_date>', depart_date)
                processed_prompt = processed_prompt.replace('<return_date>', return_date)

            response = response_template_flight_return(
                origin_city, dest_city, origin_iata, dest_iata,
                depart_date, return_date, depart_date_iso, return_date_iso,
            )

            response_parameters = {
                "task": "flight_search_return",
                "origin": origin_iata,
                "destination": dest_iata,
                "departure_date": depart_date_iso,
                "return_date": return_date_iso,
                "sort": None,
                "filters": None
            }

            record = {
                "prompt": processed_prompt,
                "response": response,
                "response_parameters": response_parameters,
                "tags": tags + ["search_flight_return", date_tag]
            }

            index += 1

            processed_data.append(record)

        self.append_to_jsonl(processed_data, output_file)
        print(f"\nProcessing complete! Generated {len(processed_data)} one-way flight records.")

    def create_oos_dataset(self, output_file, output_samples):
        prompts_templates = self.extract_prompts({'./data/raw_data/oos.txt': ['original']},
                                                 output_samples)

        processed_data = []

        for _item in prompts_templates:
            prompt, tags = _item[0], _item[1]
            response = response_template_oos()

            record = {
                "prompt": prompt,
                "response": response,
                "response_parameters": "out of scope",
                "tags": ["oos"]
            }

            processed_data.append(record)

        self.append_to_jsonl(processed_data, output_file)

    def create_one_way_depart_date_missing_dataset(self, output_file, output_samples=None):
        prompts_templates_files = {
            './data/raw_data/prompts_flight_one_way_missing_depart_date.txt': ['original'],
            './data/raw_data/prompts_flight_one_way_missing_depart_date_synthetic.txt': ['augmented']
        }
        prompts_templates = self.extract_prompts(prompts_templates_files, output_samples)

        if not prompts_templates:
            print("No prompts loaded. Please check your prompt files.")
            return

        index = 0
        processed_data = []

        for _item in prompts_templates:
            prompt, tags = _item[0], _item[1]
            origin_row, dest_row = self.get_cities(index)
            origin_city = origin_row['city_or_airport_variant']
            origin_iata = origin_row['iata_code']
            dest_city = dest_row['city_or_airport_variant']
            dest_iata = dest_row['iata_code']

            if random.random() < 0.5:
                origin_city = origin_city.lower()
            if random.random() < 0.5:
                dest_city = dest_city.lower()

            index += 1  # Move forward by 1 for next iteration

            if '<origin>' not in prompt or '<destination>' not in prompt:
                print(f"Warning: Prompt missing required placeholders. Skipping...")
                continue

            # Replace placeholders
            processed_prompt = prompt.replace('<origin>', origin_city)
            processed_prompt = processed_prompt.replace('<destination>', dest_city)

            response = response_template_flight_one_way_missing_depart_date(
                origin_city, dest_city, origin_iata, dest_iata)

            response_parameters = {
                "task": "flight_search_one_way",
                "origin": origin_iata,
                "destination": dest_iata,
                "departure_date": None,
                "sort": None,
                "filters": None
            }

            record = {
                "prompt": processed_prompt,
                "response": response,
                "response_parameters": response_parameters,
                "tags": tags + ["search_flight_one_way", "missing_departure_date"]
            }

            processed_data.append(record)

        self.append_to_jsonl(processed_data, output_file)
        print(f"\nProcessing complete! Generated {len(processed_data)} one-way flight records.")

