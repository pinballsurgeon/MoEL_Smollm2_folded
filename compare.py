import argparse
import json
from pathlib import Path

import torch

from folded_smollm2 import load


@torch.inference_mode()
def run(base, patch, prompt, steps):
    torch.set_num_threads(3)
    dense, tokenizer = load(base)
    folded, _ = load(base, patch)
    initial = tokenizer(prompt, return_tensors="pt").input_ids
    prefixes = [initial, initial]
    rows = []
    stopped = [False, False]
    eos = tokenizer.eos_token_id
    for step in range(steps):
        if all(stopped):
            break
        same = torch.equal(*prefixes)
        choices = []
        for i, model in enumerate((dense, folded)):
            if stopped[i]:
                choices.append(None)
                continue
            logits = model(prefixes[i], use_cache=False).logits[:, -1]
            token = logits.argmax(-1, keepdim=True)
            choices.append(int(token.item()))
            prefixes[i] = torch.cat((prefixes[i], token), dim=1)
            stopped[i] = choices[-1] == eos
        rows.append(dict(step=step+1, same_prefix=same, dense_id=choices[0],
                         folded_id=choices[1], dense=tokenizer.decode(prefixes[0][0, initial.shape[1]:],
                         skip_special_tokens=True), folded=tokenizer.decode(
                         prefixes[1][0, initial.shape[1]:], skip_special_tokens=True)))
    return dict(prompt=prompt, decoding="greedy", rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("--patch", type=Path, default=Path(__file__).with_name("checkpoint"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.base, args.patch, args.prompt, args.steps), indent=2)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
