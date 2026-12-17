# Blame-bench Phase 5: fine-tune Qwen2.5-1.5B-Instruct with a LoRA on the 614 prompt and answer pairs.
# Paste this whole cell into a Kaggle notebook with Accelerator set to GPU T4 x1.

import glob
import json
import os

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

# The dataset you uploaded, found automatically so the path cannot be wrong.
DATA_FILE = sorted(glob.glob("/kaggle/input/**/pairs.jsonl", recursive=True))[0]
OUTPUT_DIR = "/kaggle/working/blamebench-lora"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LENGTH = 3072
EPOCHS = 2
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8

print("reading", DATA_FILE)
rows = [json.loads(line) for line in open(DATA_FILE, encoding="utf-8") if line.strip()]
print("pairs", len(rows))

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def to_text(row: dict) -> tuple:
    """The prompt the model will see, then the answer it should learn to write."""
    answer = json.dumps(row["answer"], ensure_ascii=False)
    return row["prompt"], answer


def encode(row: dict) -> dict:
    """Tokenize the prompt and the answer, and mask the prompt out of the loss."""
    prompt, answer = to_text(row)
    prompt_ids = tokenizer(prompt + "\n\n", add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    room = MAX_LENGTH - len(answer_ids)
    # A few long prompts are cut from the front, so the candidate functions at the end survive.
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {"input_ids": input_ids, "labels": labels}


encoded = [encode(row) for row in rows]
dataset = Dataset.from_list(encoded)
print("tokenized", len(dataset))
print("longest row in tokens", max(len(item["input_ids"]) for item in encoded))

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map={"": 0})
model.config.use_cache = False

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()


def collate(batch: list) -> dict:
    """Pad a batch of variable length rows to the longest one in it."""
    width = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    labels = []
    attention = []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        attention.append([1] * len(item["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention),
    }


args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    logging_steps=10,
    save_strategy="no",
    fp16=True,
    report_to="none",
)

trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate)
trainer.train()

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("adapter written to", OUTPUT_DIR)
print("files", os.listdir(OUTPUT_DIR))

# One generation, so she can see it answering before she downloads anything.
model.eval()
sample_prompt = rows[0]["prompt"]
inputs = tokenizer(sample_prompt + "\n\n", return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=120, do_sample=False)
text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("--- sample generation ---")
print(text)
print("--- the target answer was ---")
print(json.dumps(rows[0]["answer"], ensure_ascii=False))
