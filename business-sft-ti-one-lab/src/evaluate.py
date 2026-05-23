import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "outputs/qwen-business-sft-lora-v1")
TEST_FILE = os.environ.get("TEST_FILE", "data/eval.jsonl")


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def is_valid_json(text):
    try:
        json.loads(text)
        return True
    except Exception:
        return False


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


def predict(tokenizer, model, text):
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


def main():
    rows = load_jsonl(TEST_FILE)
    tokenizer, model = load_model()
    results = []
    valid_json_count = 0
    for row in rows:
        output = predict(tokenizer, model, row["input"])
        valid = is_valid_json(output)
        valid_json_count += int(valid)
        results.append({"input": row["input"], "expected": row["output"], "actual": output, "valid_json": valid})

    os.makedirs("outputs/evaluation", exist_ok=True)
    with open("outputs/evaluation/eval_results.jsonl", "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {"total": len(rows), "valid_json_count": valid_json_count, "valid_json_rate": valid_json_count / len(rows) if rows else 0}
    with open("outputs/evaluation/eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
