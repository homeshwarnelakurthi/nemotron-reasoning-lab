# End-to-end pipeline: data -> SFT set -> LoRA training -> eval -> package.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

python -m nemotron_lab.puzzles.generate --n 3000 --seed 42 --out data/raw
python -m nemotron_lab.data.build_sft --traces data/raw/traces.jsonl --out data/sft
python -m nemotron_lab.train.train_lora --config configs/lora_sft.yaml
python -m nemotron_lab.eval.evaluate `
    --data data/raw/eval.csv `
    --adapter outputs/lora_sft/adapter `
    --backend vllm
python -m nemotron_lab.package --adapter outputs/lora_sft/adapter --out submission.zip
