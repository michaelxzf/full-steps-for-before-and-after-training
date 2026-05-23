import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
TRAIN_FILE = os.environ.get("TRAIN_FILE", "data/train.jsonl")
EVAL_FILE = os.environ.get("EVAL_FILE", "data/eval.jsonl")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs/qwen-business-sft-lora-v1")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            rows.append(json.loads(line))
    return rows


def build_prompt(example):
    return (
        "You are a business document assistant.\n"
        "Convert the input into the expected structured JSON output.\n"
        "Return only valid JSON.\n\n"
        f"Input:\n{example['input']}\n\n"
        f"Output:\n{example['output']}"
    )


def tokenize(example, tokenizer):
    text = build_prompt(example)
    tokens = tokenizer(text, truncation=True, max_length=1024, padding=False)
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = Dataset.from_list(load_jsonl(TRAIN_FILE))
    eval_dataset = Dataset.from_list(load_jsonl(EVAL_FILE))

    train_dataset = train_dataset.map(lambda x: tokenize(x, tokenizer), remove_columns=train_dataset.column_names)
    eval_dataset = eval_dataset.map(lambda x: tokenize(x, tokenizer), remove_columns=eval_dataset.column_names)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=10,
        save_steps=10,
        save_total_limit=2,
        report_to=["tensorboard"],
        logging_dir=f"{OUTPUT_DIR}/logs",
        fp16=torch.cuda.is_available(),
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator)
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Training completed. Adapter saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
