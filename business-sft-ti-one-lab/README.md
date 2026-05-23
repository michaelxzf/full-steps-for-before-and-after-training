# TI-ONE Business SFT Lab

Upload this folder or zip to TI-ONE Git Repository / Dev Machine.

## Quick start in TI-ONE Dev Machine

```bash
pip install -r requirements.txt
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct python src/infer_before.py
BASE_MODEL=sshleifer/tiny-gpt2 OUTPUT_DIR=outputs/tiny-smoke-test python src/train_sft.py
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct OUTPUT_DIR=outputs/qwen-business-sft-lora-v1 python src/train_sft.py
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct ADAPTER_DIR=outputs/qwen-business-sft-lora-v1 python src/infer_after.py
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct ADAPTER_DIR=outputs/qwen-business-sft-lora-v1 TEST_FILE=data/test.jsonl python src/evaluate.py
```

## Serve inference

```bash
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct ADAPTER_DIR=outputs/qwen-business-sft-lora-v1 uvicorn src.inference_service:app --host 0.0.0.0 --port 8000
```

Test:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"input":"Invoice from Demo Trading Ltd. Invoice No: INV-9001. Total Amount: SGD 880.","max_new_tokens":128}'
```

## Stream and measure TTFT

```bash
BASE_MODEL=Qwen/Qwen2.5-0.5B-Instruct ADAPTER_DIR=outputs/qwen-business-sft-lora-v1 uvicorn src.streaming_inference:app --host 0.0.0.0 --port 8001
```

```bash
curl -N -X POST http://localhost:8001/stream -H "Content-Type: application/json" -d '{"input":"Customer says dashboard shows 500 error.","max_new_tokens":128}'
```
