import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

test_input = """
Invoice from ABC Office Supplies.
Invoice No: INV-2024-1008
Date: 2024-11-15
Total Amount: USD 1,245.50
Due Date: 2024-12-15
Bill To: Cloud Retail Pte Ltd
"""

prompt = f"""You are a business document assistant.
Convert the following business text into structured JSON.
Return only valid JSON.

Input:
{test_input}

Output:
"""

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=0.0)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
