
import json
import urllib.request

from time import perf_counter


def generate_local_answer(model_name, messages, config):

    model_settings = config["phase3"]["model"]
    eval_settings = config["evaluation"]
    deployment = config["phase3"]["deployment"]

    api_url = deployment.get(
        "api_url",
        "http://localhost:11434/api/chat"
    )

    payload = {
        "model": model_name,
        "messages": messages,
        "think": model_settings["enable_thinking"],
        "stream": False,
        "options": {
            "temperature": eval_settings["temperature"],
            "num_predict": eval_settings["max_new_tokens"],
            "seed": config["seed"]
        }
    }

    request = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    start = perf_counter()

    with urllib.request.urlopen(
        request, timeout=180
    ) as response:
        result = json.load(response)

    latency = perf_counter() - start

    message = result["message"]
    raw_answer = message["content"]

    if not model_settings["enable_thinking"]:
        if message.get("thinking"):
            raise RuntimeError("Unexpected thinking output")

    generated_tokens = result.get("eval_count", 0)
    eval_duration = result.get("eval_duration", 0)

    tokens_per_second = (
        generated_tokens / (eval_duration / 1e9)
        if eval_duration > 0 else None
    )

    return {
        "model_answer": raw_answer.strip(),
        "raw_answer": raw_answer,
        "latency": round(latency, 6),
        "generated_tokens": generated_tokens,
        "tokens_per_second": (
            round(tokens_per_second, 2)
            if tokens_per_second is not None else None
        )
    }
