import os
import time
import json
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "outputs/qwen-business-sft-lora-v1")

app = FastAPI()
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()


class PredictionRequest(BaseModel):
    input: str
    max_new_tokens: int = 128


def is_valid_json(text):
    try:
        json.loads(text)
        return True
    except Exception:
        return False


def warmup():
    prompt = "Return only valid JSON.\nInput: test\nOutput:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=8, do_sample=False, temperature=0.0)


warmup()


@app.get("/health")
def health():
    return {"status": "ok", "base_model": BASE_MODEL, "adapter": ADAPTER_DIR}


@app.post("/predict")
def predict(request: PredictionRequest):
    request_start = time.time()
    prompt = f"""Return only valid JSON.

Input:
{request.input}

Output:
"""
    tokenize_start = time.time()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    tokenize_end = time.time()
    generation_start = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=request.max_new_tokens, do_sample=False, temperature=0.0)
    generation_end = time.time()
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    result = result.split("Output:")[-1].strip() if "Output:" in result else result.strip()
    request_end = time.time()
    input_tokens = inputs["input_ids"].shape[-1]
    output_tokens = outputs.shape[-1] - input_tokens
    generation_latency = generation_end - generation_start
    log = {
        "event": "prediction",
        "valid_json": is_valid_json(result),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_latency_seconds": round(request_end - request_start, 4),
        "tokens_per_second": round(output_tokens / generation_latency, 2) if generation_latency > 0 else 0,
    }
    print(json.dumps(log))
    return {
        "output": result,
        "quality": {"valid_json": is_valid_json(result)},
        "metrics": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_latency_seconds": round(request_end - request_start, 4),
            "tokenization_latency_seconds": round(tokenize_end - tokenize_start, 4),
            "generation_latency_seconds": round(generation_latency, 4),
            "tokens_per_second": round(output_tokens / generation_latency, 2) if generation_latency > 0 else 0,
        },
    }
