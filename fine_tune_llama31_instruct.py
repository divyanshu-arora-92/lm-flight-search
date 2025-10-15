import json
from unsloth import FastLanguageModel
import torch
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments, DataCollatorForSeq2Seq
from prompts import system_prompt_for_fine_tune

MAX_SEQ_LENGTH = 1024  # Maximum input tokens
MAX_OUTPUT_LENGTH = 512  # Maximum output tokens
LEARNING_RATE = 0.0002
EFFECTIVE_BATCH_SIZE = 16
PER_DEVICE_BATCH_SIZE = 2  # Optimized for L4 24GB GPU
GRADIENT_ACCUMULATION_STEPS = EFFECTIVE_BATCH_SIZE // PER_DEVICE_BATCH_SIZE  # 8 steps

# LoRA Configuration
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.1

TRAIN_FILE = "/content/zero_shot_fine_tuning.jsonl"
VAL_FILE = "/content/zero_shot_validation.jsonl"
MODEL_OUTPUT_DIR = "/content/output/llama-3.1-8b-flight-search"

print("Loading Llama 3.1 8B model with Unsloth...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Meta-Llama-3.1-8B-instruct",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=torch.bfloat16,  # Full precision training with bfloat16
    load_in_4bit=False,  # No quantization
)

print("Configuring LoRA...")

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
    use_rslora=False,
    loftq_config=None,
)

def load_jsonl(filepath):
    """Load JSONL file - only extract prompt and response"""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():  # Skip empty lines
                item = json.loads(line.strip())
                # Only keep prompt and response fields
                data.append({
                    'prompt': item['prompt'],
                    'response': item['response']
                })
    return data

def format_prompt(example):
    """Format data into Llama 3.1 chat template"""
    prompt = example['prompt']
    response = example['response']

    # Llama 3.1 chat format
    formatted_text = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt_for_fine_tune()}<|eot_id|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}<|eot_id|>"""

    return {"text": formatted_text}

print("Loading datasets...")
# File paths
train_data = load_jsonl(TRAIN_FILE)
val_data = load_jsonl(VAL_FILE)

# Filter out samples missing 'prompt' or 'response' keys
train_data = [item for item in train_data if 'prompt' in item and 'response' in item]
val_data = [item for item in val_data if 'prompt' in item and 'response' in item]


print(f"Training samples: {len(train_data)}")
print(f"Validation samples: {len(val_data)}")

# Convert to HuggingFace Dataset
train_dataset = Dataset.from_list(train_data)
val_dataset = Dataset.from_list(val_data)

# Format datasets
train_dataset = train_dataset.map(format_prompt, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(format_prompt, remove_columns=val_dataset.column_names)

training_args = TrainingArguments(
    output_dir=MODEL_OUTPUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
    per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    warmup_steps=15,
    num_train_epochs=2,
    learning_rate=LEARNING_RATE,
    fp16=False,
    bf16=True,  # Use bfloat16 for L4 GPU
    logging_steps=10,
    optim="adamw_torch",  # Standard AdamW optimizer (no quantization)
    weight_decay=0.05,
    lr_scheduler_type="linear",
    seed=42,
    save_strategy="epoch",
    eval_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",  # Change to "wandb" or "tensorboard" if needed
    gradient_checkpointing=True,  # Enable to save memory
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
    args=training_args,
    packing=False,  # Can set to True for efficiency with short sequences
)

trainer_stats = trainer.train()

# ============================================================================
# Save Model
# ============================================================================
print("\nSaving fine-tuned model...")

# Save LoRA adapters
model.save_pretrained(f"{MODEL_OUTPUT_DIR}-lora")
tokenizer.save_pretrained(f"{MODEL_OUTPUT_DIR}-lora")

# Save merged model (optional - combines base model + LoRA)
model.save_pretrained_merged(f"{MODEL_OUTPUT_DIR}-merged", tokenizer, save_method="merged_16bit")
