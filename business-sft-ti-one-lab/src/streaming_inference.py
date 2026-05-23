import os
import time
import threading
import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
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


class StreamRequest(BaseModel):
    input: str
    max_new_tokens: int = 128


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/stream")
def stream_predict(request: StreamRequest):
    request_start = time.time()
    prompt = f"""Return only valid JSON.

Input:
{request.input}

Output:
"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(**inputs, streamer=streamer, max_new_tokens=request.max_new_tokens, do_sample=False, temperature=0.0)
    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    def token_generator():
        first_token_time = None
        for token in streamer:
            if first_token_time is None:
                first_token_time = time.time()
                ttft = first_token_time - request_start
                yield f"[METRIC] ttft_seconds={ttft:.4f}\n"
            yield token

    return StreamingResponse(token_generator(), media_type="text/plain")
