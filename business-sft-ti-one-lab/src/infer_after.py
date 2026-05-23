import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "outputs/qwen-business-sft-lora-v1")


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()
    return tokenizer, model


def predict(text):
    tokenizer, model = load_model()
    prompt = f"""Return only valid JSON.

Input:
{text}

Output:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=0.0)
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result.split("Output:")[-1].strip() if "Output:" in result else result.strip()


if __name__ == "__main__":
    sample = "Invoice from Demo Trading Ltd. Invoice No: INV-9001. Total Amount: SGD 880. Due Date: 2025-01-30. Bill To: Ocean Retail Group."
    print(predict(sample))
