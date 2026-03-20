# Cantonese Meeting Transcription — Claude Code Context

## Project Purpose
Transcribe Cantonese meeting recordings (`meeting.wav`) to timed Traditional Chinese text (HK standard).

## Environment
- Anaconda environment: `PyTorch291`
- Python: 3.13.9
- PyTorch: 2.9.1+cu130

## GPU
- RTX 2070 Super Max-Q (8 GB VRAM, compute capability 7.5)
- **Use `torch.float16`** — NOT bfloat16 (compute 7.5 has native fp16 Tensor Cores; bf16 uses slow software emulation)

## Critical Import Order
Always set `KMP_DUPLICATE_LIB_OK=TRUE` **before** importing torch:
```python
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
```

## ASR Models
- `Qwen/Qwen3-ASR-1.7B` (~3.4 GB VRAM)
- `Qwen/Qwen3-ForcedAligner-0.6B` (~1.2 GB VRAM)
- Combined ~4.6 GB, leaving ~3.4 GB headroom on 8 GB GPU

## Output
- Traditional Chinese via OpenCC `s2hk` config (Simplified → HK Traditional)
- `meeting.srt` — SRT subtitle file with timestamps
- `meeting.txt` — plain text transcript

## Key Parameters
- `max_inference_batch_size=1` — **do not increase**; batch size 16 causes KV cache overflow on 8 GB VRAM (each 3-min audio produces ~2250 audio tokens; 16 samples × that overflows VRAM and causes hour-long hangs)
- `max_new_tokens=1024` — sufficient for 3-min Cantonese chunks (~300–500 tokens expected)
- Audio chunks: **3 minutes** — matches forced aligner's internal `MAX_FORCE_ALIGN_INPUT_SECONDS=180`
- Incremental save: each chunk is written to disk immediately after completion for monitoring/resume
