
import argparse
import subprocess
import sys
import yaml

from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load_config():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# 1. Merge adapter with FP16 base model

def merge_model(adapter_path, output_dir, config):

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    model_id = config["phase3"]["model"]["model_id"]
    deployment = config["phase3"]["deployment"]

    dtype = getattr(torch, deployment["merge_dtype"])

    merged_path = Path(output_dir) / "merged"

    if merged_path.exists():
        raise FileExistsError(merged_path)

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto"
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_path
    )

    merged_model = model.merge_and_unload(
        safe_merge=True
    )

    merged_model.save_pretrained(
        merged_path,
        safe_serialization=True
    )

    tokenizer.save_pretrained(merged_path)

    print("Merged model saved:", merged_path)

    return merged_path


# 2. Convert merged model to GGUF

def convert_model(output_dir, llama_cpp_path, config):

    output_dir = Path(output_dir)
    llama_cpp_path = Path(llama_cpp_path)

    merged_path = output_dir / "merged"

    if not merged_path.exists():
        raise FileNotFoundError(merged_path)

    quantization = config["phase3"]["deployment"][
        "quantization_method"
    ]

    f16_path = output_dir / "model-F16.gguf"
    final_path = output_dir / f"model-{quantization}.gguf"

    converter = llama_cpp_path / "convert_hf_to_gguf.py"

    quantizer = (
        llama_cpp_path / "build" / "bin" / "llama-quantize"
    )

    for path in [converter, quantizer]:
        if not path.is_file():
            raise FileNotFoundError(path)

    for path in [f16_path, final_path]:
        if path.exists():
            raise FileExistsError(path)

    # Convert to FP16 GGUF
    subprocess.run([
        sys.executable,
        str(converter),
        str(merged_path),
        "--outfile", str(f16_path),
        "--outtype", "f16"
    ], check=True)

    # Quantize to Q4_K_M
    subprocess.run([
        str(quantizer),
        str(f16_path),
        str(final_path),
        quantization
    ], check=True)

    print("Final GGUF saved:", final_path)

    return final_path


# 3. Command-line interface

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["merge", "convert"],
        required=True
    )

    parser.add_argument("--adapter")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--llama-cpp")

    args = parser.parse_args()
    config = load_config()

    if args.stage == "merge":

        if not args.adapter:
            parser.error("--adapter is required for merge")

        merge_model(
            args.adapter,
            args.output_dir,
            config
        )

    elif args.stage == "convert":

        if not args.llama_cpp:
            parser.error("--llama-cpp is required for convert")

        convert_model(
            args.output_dir,
            args.llama_cpp,
            config
        )
