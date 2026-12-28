"""LoRA fine-tuning of Qwen3-1.7B on outputs/llm/train.jsonl. The loss counts only the words of the answer.

All settings were fixed before training. The validation part (5% of the training file) is only watched, not used to choose.
Run with the graphics-card environment: E:\\bc-tools\\venv-gpu\\Scripts\\python.exe train_lora.py [--steps N for a short trial]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.update(USE_HUB_KERNELS="NO", HF_HUB_OFFLINE="1")  # no extra code from the internet; must be set before the imports
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parents[1] / "outputs" / "llm"
SETTINGS = {"base": "Qwen/Qwen3-1.7B", "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "rank": 16, "alpha": 32, "dropout": 0.05, "learning_rate": 1e-4,
            "weight_decay": 0.01, "epochs": 2, "batch": 4, "accumulate": 4, "warmup": 0.05, "seed": 42}


def encode(tok, r: dict) -> tuple[list[int], list[int]]:
    prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = tok(prompt, add_special_tokens=False)["input_ids"]
    b = tok(r["answer"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return a + b, [-100] * len(a) + b


def batches(rows: list, size: int, rng: random.Random):
    """Similar lengths together, in random order."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + rng.random() * 100)
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(groups)
    for g in groups:
        width = max(len(rows[i][0]) for i in g)
        pad = lambda seq, v: seq + [v] * (width - len(seq))
        yield (torch.tensor([pad(rows[i][0], 151643) for i in g]).cuda(), torch.tensor([pad(rows[i][1], -100) for i in g]).cuda(),
               torch.tensor([pad([1] * len(rows[i][0]), 0) for i in g]).cuda())


def loss_of(model, ids, labels, mask):
    """Mean loss over the answer tokens. Only the positions just before an answer token are scored, which saves time and memory."""
    target = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], 1)
    keep = (target != -100).any(0).nonzero().squeeze(1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits
    return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), target[:, keep].flatten(), ignore_index=-100)


@torch.no_grad()
def validate(model, rows) -> float:
    model.eval()
    values = [float(loss_of(model, *b)) for b in batches(rows, 4, random.Random(0))]
    model.train()
    return sum(values) / len(values)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--base", default=r"E:\bc-tools\llm\qwen3-1.7b")
    args.add_argument("--save", default=r"E:\bc-tools\llm\breast-ai-assistant")
    args.add_argument("--steps", type=int, default=0)
    args = args.parse_args()
    s = SETTINGS
    random.seed(s["seed"]), torch.manual_seed(s["seed"])
    tok = AutoTokenizer.from_pretrained(args.base)
    data = [encode(tok, json.loads(line)) for line in (OUT / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    cut = len(data) // 20
    valid, train = data[:cut], data[cut:]
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()  # needs less memory
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=s["rank"], lora_alpha=s["alpha"], lora_dropout=s["dropout"], task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(train)} training, {len(valid)} validation, {sum(p.numel() for p in params):,} trainable values, longest {max(len(x[0]) for x in data)} tokens", flush=True)
    opt = torch.optim.AdamW(params, lr=s["learning_rate"], weight_decay=s["weight_decay"])
    total = s["epochs"] * math.ceil(math.ceil(len(train) / s["batch"]) / s["accumulate"])
    warm = max(1, int(total * s["warmup"]))
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, i / total)))))
    start, log, step, rng = time.time(), [], 0, random.Random(s["seed"])
    log.append({"step": 0, "validation_loss": validate(model, valid)})
    print(log[-1], flush=True)
    for epoch in range(s["epochs"]):
        todo, running = list(batches(train, s["batch"], rng)), []
        for i, b in enumerate(todo, 1):
            loss = loss_of(model, *b)
            (loss / s["accumulate"]).backward()
            running.append(float(loss.detach()))
            if i % s["accumulate"] and i < len(todo):
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), plan.step(), opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == args.steps:
                log.append({"step": step, "training_loss": sum(running) / len(running)})
                running = []
                print(f"step {step}/{total} loss {log[-1]['training_loss']:.4f} {time.time() - start:.0f} s, memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if step == args.steps:
                return
        log.append({"step": step, "epoch": epoch + 1, "validation_loss": validate(model, valid)})
        print(log[-1], flush=True)
    model.save_pretrained(OUT / "adapter")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(args.save)
    tok.save_pretrained(args.save)
    (OUT / "training.json").write_text(json.dumps({"settings": s, "training_examples": len(train), "validation_examples": len(valid), "trainable_values": sum(p.numel() for p in params),
                                                   "minutes": round((time.time() - start) / 60, 1), "log": log}, indent=1), encoding="utf-8")
    print("saved", args.save)


if __name__ == "__main__":
    main()
