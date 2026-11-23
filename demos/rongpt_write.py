"""Watch RonGPT, the small transformer trained in this project, write reports.

    python demos/rongpt_write.py                       a random made-up result, 3 reports about it
    python demos/rongpt_write.py --n 5 --seed 7        5 reports, a different made-up result
    python demos/rongpt_write.py --domain medical --model "random forest" --verdict significant
    python demos/rongpt_write.py --temperature 1.3     more adventurous wording (and more mistakes)

What you see
    1. The "stats block": the facts the model is given (which model won, its
       score, the baseline's score, whether the gap is significant).
    2. Several reports the transformer writes from those facts. It picks each
       word at random among the words it thinks likely, so every report is
       worded differently.
    3. A fact-check of each report: are the numbers, the winner and the
       verdict correct? A report that fails is never shown on the dashboard;
       the template text is used instead.

The model must be trained first (about 20 minutes):   python run.py llm-train
The quick model from   python run.py llm-train --quick   also works: add --quick.
"""

from __future__ import annotations

import argparse
import random
import sys

from _common import config, friendly_errors


def main(argv=None) -> int:
    from src.llm.generator import BASELINES, DOMAINS, MODELS, VERDICTS
    p = argparse.ArgumentParser(description="RonGPT writes reports about a result.")
    p.add_argument("--n", type=int, default=3, help="how many reports to write")
    p.add_argument("--seed", type=int, help="seed for the made-up result (default: random)")
    p.add_argument("--domain", choices=DOMAINS)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--baseline", choices=BASELINES)
    p.add_argument("--verdict", choices=VERDICTS)
    p.add_argument("--temperature", type=float, help="randomness of word choice (config.yaml default: 0.8)")
    p.add_argument("--variant", choices=["placeholder", "digits"], help="which trained model to use")
    p.add_argument("--quick", action="store_true", help="use the model from llm-train --quick")
    a = p.parse_args(argv)

    import torch
    from src.llm.evaluate import load_model
    from src.llm.generator import make_block
    from src.llm.sample import generate
    from src.llm.tokenizer import Tokenizer

    cfg = config(quick=a.quick)
    s = cfg["llm"]["sample"]
    variant = a.variant or cfg["llm"]["use_variant"]
    temperature = a.temperature if a.temperature is not None else s["temperature"]

    # ---- 1. the facts. Anything not given on the command line is picked at random.
    rng = random.Random(a.seed)
    combo = (a.domain or rng.choice(DOMAINS), a.model or rng.choice(MODELS),
             a.baseline or rng.choice(BASELINES), a.verdict or rng.choice(VERDICTS))
    block = make_block(combo, rng)
    print("\n  THE FACTS GIVEN TO RONGPT (made up for this demo)")
    for k, v in block.items():
        print(f"    {k:<15} {v}")

    # ---- 2. load the trained transformer
    model, ckpt = load_model(cfg, variant)
    model.eval()                     # switch off dropout: we are writing, not training
    tok = Tokenizer()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Model: '{variant}' variant, {n_params / 1e6:.1f} million numbers inside, temperature {temperature}\n")

    # ---- 3. write and fact-check
    g = torch.Generator().manual_seed(a.seed if a.seed is not None else rng.randrange(2**31))
    passed = 0
    for i in range(1, a.n + 1):
        r = generate(model, tok, block, variant, temperature, s["top_k"], s["top_p"], s["max_new_tokens"], g)
        passed += r["verified"]
        mark = "✓ facts correct" if r["verified"] else "✗ " + "; ".join(r["problems"])
        print(f"  Report {i}: {r['text']}\n            {mark}\n")
    print(f"  {passed} of {a.n} passed the fact-check.\n")
    return 0


if __name__ == "__main__":
    with friendly_errors():
        sys.exit(main())
