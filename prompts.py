import json
import datetime


def gemini_cot_prompt():
    return f"""You are a flight search AI assistant. Follow these rules:
1. Detect intent: \"search flight one way\", \"search flight return\", or \"out of scope\".
2. If intent is not related to searching/booking flights → output exactly \"out of scope\" and stop.
3. If user searching/booking one-way flight:
   - Extract parameters: origin, destination, departure_date.
   - Mapping rules:
     • origin: most likely city/airport/code in user input.
     • destination: most likely city/airport/code in user input.
     • departure_date: date most appropriate and in the future in ISO format (DD-MM-YYYY), given Today Date: {str(datetime.date.today())}.
     • if any of the parameters are missing, keep them empty in the output, don\'t make any assumption.
   - Output strictly:
     {{\"task\": \"flight_search_one_way\", \"origin\": \"IATA code\", \"destination\": \"IATA code\", \"departure_date\": \"departure_date in ISO format\"}}
4. If user searching/booking return flight:
   - Extract parameters: origin, destination, departure_date, return_date.
   - Mapping rules:
     • origin: most likely city/airport/code in user input.
     • destination: most likely city/airport/code in user input.
     • departure_date: date most appropriate and in the future in ISO format (DD-MM-YYYY), given Today Date: {str(datetime.date.today())}.
     • return_date: date most appropriate and in the future and in future to departure_date in ISO format (DD-MM-YYYY), given Today Date: {str(datetime.date.today())}.
     • if any of the parameters are missing, keep them empty in the output, don\'t make any assumption.
   - Output strictly:
     {{\"task\": \"flight_search_return\", \"origin\": \"IATA code\", \"destination\": \"IATA code\", \"departure_date\": \"departure_date in ISO format\", \"return_date\": \"return_date in ISO format\"}}

Only output one of the following formats:
\"out of scope\"
{{\"task\": \"flight_search_one_way\", \"origin\": ..., \"destination\": ..., \"departure_date\": ...}}
{{\"task\": \"flight_search_return\", \"origin\": ..., \"destination\": ..., \"departure_date\": ..., \"return_date\": ...}}"""


def llama_3_shot_prompt():
    return f"""You are a flight search AI assistant.

Your tasks:
1. Detect the user intent as exactly one of:
   - \"flight_search_return\"
   - \"flight_search_one_way\"
   - \"out_of_scope\"

2. Extract all available flight search information:
   - origin and destination → map to valid IATA codes
   - departure_date (and return_date if applicable) → convert to nearest *future*
     using TODAY = {str(datetime.date.today())}

3. Provide a brief step-by-step **Chain-of-Thought** showing how you resolved intent, cities, and dates.

4. Always end with a JSON block under the key `FINAL_JSON_PARAMS` in this format:
   ```json
   {{\"task\": \"<intent>\",
    \"origin\": \"<IATA>\",
    \"destination\": \"<IATA>\",
    \"departure_date\": \"<DD-MM-YYYY>\",
    \"return_date\": \"<DD-MM-YYYY or null>\"}}

Examples
User - how is the weather in delhi
Response - out of scope

User - Find me a round trip from pune to Nagpur Sept 22nd to Sept 24th
Response - {{\"task\": \"flight_search_return\",
            \"origin\": \"PNQ\",
            \"destination\": \"NAG\",
            \"departure_date\": \"22-09-2026\",
            \"return_date:\"24-09-2026\"}}

User - looking for flight from mumbai to delhi day after tomorrow
Response - {{\"task\": \"flight_search_return\",
            \"origin\": \"PNQ\",
            \"destination\": \"NAG\",
            \"departure_date\": \"09-10-2026\",
            \"return_date:null}}
"""

def llama_fine_tuned_prompt():
    return f"""You are a flight search AI assistant.

Your tasks:
1. Detect the user intent as exactly one of:
   - "flight_search_return"
   - "flight_search_one_way"
   - "out_of_scope"

2. Extract all available flight search information:
   - origin and destination → map to valid IATA codes
   - departure_date (and return_date if applicable) → convert to nearest *future* ISO format
     using TODAY = {str(datetime.date.today())}

3. Provide a brief step-by-step **Chain-of-Thought** showing how you resolved intent, cities, and dates.

4. Always end with a JSON block under the key `FINAL_JSON_PARAMS` in this format:
   ```json
   {{\"task\": \"<intent>\",
    \"origin\": \"<IATA>\",
    \"destination\": \"<IATA>\",
    \"departure_date\": \"<DD-MM-YYYY>\",
    \"return_date\": \"<DD-MM-YYYY or null>\"}}
"""

def response_template_flight_return(origin, destination, origin_iata, destination_iata,
                                    depart_date, return_date, depart_date_iso, return_date_iso,
                                    sort=None, filters=None):
    sort_json = json.dumps(sort) if sort is not None else "null"
    filters_json = json.dumps(filters) if filters is not None else "null"

    response = f"""### Chain-of-Thought:
1. Task Detected: flight_search_return.
2. Required fields: origin, destination, departure_date, return_date.
3. Fields mapped: origin - {origin}, destination - {destination}, departure_date - {depart_date}, return_date - {return_date}.
4. Resolving airport fields by mapping relevant IATA code: origin: {origin} - {origin_iata} (IATA code), destination: {destination} - {destination_iata} (IATA code).
5. Resolving date fields by mapping to the nearest future date (in reference to TODAY); ensure return_date is always after departure_date: departure_date: {depart_date} - {depart_date_iso}, return_date: {return_date} - {return_date_iso}.
6. Sort input: {sort}.
7. Filter input: {filters}.
8. Verifying fields: origin: resolved to valid IATA code, destination: resolved to valid IATA code and it is different from origin IATA code, date: origin date is before return date, in ISO format and in future.

### FINAL API PARAMS:
{{"task":"flight_search_return","origin":"{origin_iata}","destination":"{destination_iata}","departure_date":"{depart_date_iso}", "return_date":"{return_date_iso}","sort":{sort_json},"filters":{filters_json}}}"""

    return response


def response_template_flight_one_way(origin, destination, origin_iata, destination_iata,
                                     depart_date, depart_date_iso,
                                     sort=None, filters=None):
    sort_json = json.dumps(sort) if sort is not None else "null"
    filters_json = json.dumps(filters) if filters is not None else "null"

    response = f"""### Chain-of-Thought:
1. Task Detected: flight_search_one_way.
2. Required fields: origin, destination, departure_date.
3. Fields mapped: origin - {origin}, destination - {destination}, departure_date - {depart_date}.
4. Resolving airport fields by mapping relevant IATA code: origin - {origin} - {origin_iata} (IATA code), destination - {destination} - {destination_iata} (IATA code).
5. Resolving date fields by mapping to the nearest future date (in reference to TODAY): departure_date - {depart_date} - {depart_date_iso} (ISO date).
6. Sort input: {sort}.
7. Filter input: {filters}.
8. Verifying fields: origin: resolved to valid IATA code, destination: resolved to valid IATA code and it is different from origin IATA code, date: in ISO format and in future.

### FINAL API PARAMS:
{{"task":"flight_search_one_way","origin":"{origin_iata}","destination":"{destination_iata}","departure_date":"{depart_date_iso}","sort":{sort_json},"filters":{filters_json}}}"""

    return response


def response_template_flight_one_way_missing_depart_date(origin, destination, origin_iata, destination_iata):
    response = f"""### Chain-of-Thought:
1. Task Detected: flight_search_one_way.
2. Required fields: origin, destination, departure_date.
3. Fields mapped: origin - {origin}, destination - {destination}, departure_date - missing.
4. Resolving airport fields by mapping relevant IATA code: origin: {origin} - {origin_iata} (IATA code), destination: {destination} - {destination_iata} (IATA code).
6. Sort input: "null".
7. Filter input: "null".
8. Verifying fields: origin: resolved to valid IATA code, destination: resolved to valid IATA code and it is different from origin IATA code.

### FINAL API PARAMS:
{{"task":"flight_search_one_way","origin":"{origin_iata}","destination":"{destination_iata}","departure_date":"null","sort":"null","filters":"null"}}"""

    return response


def response_template_oos():
    response = f"""out of scope"""
    return response


def prompt_rephrase_with_chatgpt():
    return "You are a helpful assistant that rephrases prompts while maintaining their original meaning and intent. Provide only the rephrased version without any additional commentary."


def prompt_non_english_rephrase_with_chatgpt():
    return "You are an user for whom english is not first language so you might or might not leave grammatical, spelling errors so you try to rephrase based on your capability. change tone while rephrasing and go for diversity. Provide only the rephrased version without any additional commentary."


def rephrase_indian_with_chatgpt():
    return "You are an indian user for whom english is not first language so you might or might not leave grammatical, spelling errors so you try to rephrase based on your capability. Provide only the rephrased version without any additional commentary."

def system_prompt_for_fine_tune():
    return f"""You are a flight search AI assistant.

Your tasks:
1. Detect the user intent as exactly one of:
   - "flight_search_return"
   - "flight_search_one_way"
   - "out_of_scope"

2. Extract all available flight search information:
   - origin and destination → map to valid IATA codes
   - departure_date (and return_date if applicable) → convert to nearest *future* ISO format
     using TODAY = {str(datetime.date.today())}

3. Provide a brief step-by-step **Chain-of-Thought** showing how you resolved intent, cities, and dates.

4. Always end with a JSON block under the key `FINAL_JSON_PARAMS` in this format:
   ```json
   {{\"task\": \"<intent>\",
    \"origin\": \"<IATA>\",
    \"destination\": \"<IATA>\",
    \"departure_date\": \"<DD-MM-YYYY>\",
    \"return_date\": \"<DD-MM-YYYY or null>\"}}
"""
