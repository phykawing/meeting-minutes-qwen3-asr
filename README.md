# Cantonese Meeting Transcription

Transcribes Cantonese meeting recordings to timed Traditional Chinese text (HK standard) using Qwen3-ASR-1.7B, running locally on an NVIDIA GPU.

## Prerequisites

- Python 3.10+
- CUDA-capable NVIDIA GPU (tested on RTX 2070 Super Max-Q, 8 GB VRAM)
- Anaconda environment `PyTorch291` with PyTorch 2.9.1+cu130

## Installation

Activate the environment and install dependencies:

```bash
conda activate PyTorch291
pip install qwen-asr opencc-python-reimplemented
```

## Usage

Place `meeting.wav` in the same directory as `transcribe.py`, then run:

```bash
conda activate PyTorch291
python transcribe.py
```

The first run will download the models (~6.2 GB total: 4.4 GB ASR + 1.8 GB aligner) from Hugging Face automatically.

## Output Files

| File | Description |
|------|-------------|
| `meeting.srt` | SRT subtitle file with timestamps — open in video players or editors |
| `meeting.txt` | Plain text transcript without timestamps — for easy reading and copying |

Both files contain Traditional Chinese text in HK standard.

## GPU / Hardware Notes

- **VRAM**: Both models use ~4.6 GB VRAM. Batch size is fixed at 1 — larger batches overflow VRAM with long audio and cause multi-hour hangs.
- **Precision**: Uses `float16` (not `bfloat16`) — RTX 20-series (compute 7.5) has native fp16 Tensor Cores; bf16 is hardware-accelerated only from compute 8.0+.
- **Chunk size**: Audio is split into 3-minute chunks to match the forced aligner's internal limit (`MAX_FORCE_ALIGN_INPUT_SECONDS=180`).
- **Incremental output**: Each chunk is written to `meeting.srt` / `meeting.txt` immediately after processing, so you can monitor progress in real time.
- **Estimated runtime**: ~37 minutes for a 108-minute recording on RTX 2070 Super Max-Q (~1 min/chunk).
