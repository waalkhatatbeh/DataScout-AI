
import torch

from time import perf_counter
from transformers import AutoModelForCausalLM, AutoTokenizer


# 1. Load model and tokenizer

def load_model(config):

    settings = config["phase3"]["model"]

    model_id = settings["model_id"]
    dtype = getattr(torch, settings["dtype"])

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="cuda"
    )

    model.eval()

    print("Model:", model_id)
    print("Device:", model.device)
    print("Precision:", model.dtype)

    return model, tokenizer


# 2. Generate model answer

def generate_answer(model, tokenizer, messages, config):

    model_settings = config["phase3"]["model"]
    eval_settings = config["phase3"]["evaluation"]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=model_settings["enable_thinking"],
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    torch.cuda.synchronize()
    start = perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=config["evaluation"]["max_new_tokens"],
            do_sample=eval_settings["do_sample"],
            num_beams=eval_settings["num_beams"],
            pad_token_id=tokenizer.eos_token_id
        )

    torch.cuda.synchronize()
    latency = perf_counter() - start

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    raw_answer = tokenizer.decode(generated_tokens)

    return {
        "model_answer": answer,
        "raw_answer": raw_answer,
        "latency": round(latency, 6)
    }
