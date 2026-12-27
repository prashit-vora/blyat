# BLYAT-1

**Behavioral Language model for Yelling At Teammates**

*Predicting the next insult, one token at a time.*

A small decoder trained from scratch in tinygrad to sound like a tilted CS2 player.
Inspired by [EBLAN](https://github.com/face-hh/eblan). The first experiment is to see
how much timing and sarcasm a small model can learn from short matches.

## Measure the data first

[FaceDev's CS2 Chat Toxicity 5M](https://huggingface.co/datasets/facedev0/cs2-chat-toxicity-5m)
is gated and licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Review the access conditions on Hugging Face. Keep chat logs out of Git.

After gaining access, run the following with uv to profile the first 1,000 training matches.

```sh
uvx hf auth login
uv run --with datasets python scripts/profile_chat.py
```

The card reports 5M turns across 340,202 matches, with a median of nine turns.
Each row is an ordered match. Preserve the supplied splits and reset speaker IDs
and attention at match boundaries. Start with English and language-neutral turns
labelled none or banter. Break context at excluded turns to avoid inventing replies.
Audit samples before trusting the automated labels.

## First experiment

1. Implement a turn encoder. For example, encode a synthetic exchange as
   `<P1> rush b <eot> <P2> with what money <eot>`. Test that the same speaker
   keeps their ID and that the next match starts fresh.
2. Fit byte-level BPE on training text only. Compare 4,096 and 8,192 tokens
   by held-out bytes per token and match coverage at 128 and 256 positions.
3. Start with a 2-layer, width-128 smoke test. Overfit one batch in FP32.
   Compare logits, loss, gradients and one AdamW update against PyTorch
   using identical weights. Changing future tokens must leave earlier logits unchanged.
4. Try 8 layers, width 384, 6 heads, a 4x MLP and tied embeddings (~17.4M
   parameters at 8,192 tokens). Track validation loss and sample fixed prompts
   before increasing banter sampling. Reserve test matches for the final comparison.
5. Benchmark eager vs TinyJit after warmup with synchronized timings and equal
   non-padding tokens. Record device, revision, tokens/s and peak memory.
   Test BF16 next, then FP8. Reduce numerical discrepancies to standalone
   examples before proposing upstream changes.
