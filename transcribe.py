import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
import sys
import tempfile
import wave

# Force UTF-8 stdout so Chinese characters print correctly on Windows
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from qwen_asr import Qwen3ASRModel
import opencc

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AUDIO_FILE = "meeting.wav"
OUTPUT_SRT = "meeting.srt"
OUTPUT_TXT = "meeting.txt"

CHUNK_DURATION_SECS = 3 * 60  # 3 min — matches forced aligner's internal limit
DTYPE = torch.float16          # RTX 2070 (compute 7.5) — fp16, not bf16

# Subtitle segment constraints
MAX_SEGMENT_CHARS = 40
MAX_SEGMENT_DURATION = 5.0  # seconds

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp: HH:MM:SS,mmm"""
    ms = int(round(seconds * 1000))
    h = ms // 3_600_000; ms %= 3_600_000
    m = ms // 60_000;    ms %= 60_000
    s = ms // 1000;      ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def extract_chunk(src_path, start_frame, end_frame, dest_path,
                  n_channels, sampwidth, framerate):
    with wave.open(src_path, "rb") as src:
        src.setpos(start_frame)
        frames = src.readframes(end_frame - start_frame)
    with wave.open(dest_path, "wb") as dst:
        dst.setnchannels(n_channels)
        dst.setsampwidth(sampwidth)
        dst.setframerate(framerate)
        dst.writeframes(frames)


def group_items_into_segments(items, converter, offset_secs):
    """
    Merge character-level ForcedAlignResult items into subtitle segments.
    Applies chunk time offset and OpenCC conversion.
    Returns list of {'text', 'start', 'end'}.
    """
    if not items:
        return []

    SPLIT_PUNCT = set("，。！？；：…\n,!?;")
    segments = []
    seg_text = ""
    seg_start = items[0].start_time + offset_secs
    seg_end = items[0].end_time + offset_secs

    for item in items:
        char = converter.convert(item.text)
        abs_start = item.start_time + offset_secs
        abs_end = item.end_time + offset_secs
        duration = abs_end - seg_start
        would_exceed_chars = len(seg_text) + len(char) > MAX_SEGMENT_CHARS
        would_exceed_time = duration > MAX_SEGMENT_DURATION
        ends_sentence = bool(seg_text and seg_text[-1] in SPLIT_PUNCT)

        if seg_text and (would_exceed_chars or would_exceed_time or ends_sentence):
            segments.append({"text": seg_text.strip(), "start": seg_start, "end": seg_end})
            seg_text = char
            seg_start = abs_start
        else:
            seg_text += char

        seg_end = abs_end

    if seg_text.strip():
        segments.append({"text": seg_text.strip(), "start": seg_start, "end": seg_end})

    return segments


def append_segments_to_files(segments, srt_path, txt_path, srt_index):
    """Write segments to SRT and TXT files in append mode. Returns next SRT index."""
    with open(srt_path, "a", encoding="utf-8") as sf, \
         open(txt_path, "a", encoding="utf-8") as tf:
        for seg in segments:
            sf.write(f"{srt_index}\n")
            sf.write(f"{format_timestamp(seg['start'])} --> {format_timestamp(seg['end'])}\n")
            sf.write(f"{seg['text']}\n\n")
            tf.write(seg["text"])
            if seg["text"] and seg["text"][-1] in "。！？\n":
                tf.write("\n")
            srt_index += 1
    return srt_index


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading OpenCC converter (Simplified → HK Traditional)…")
    converter = opencc.OpenCC("s2hk")

    print(f"Loading Qwen3-ASR-1.7B + ForcedAligner-0.6B on CUDA ({DTYPE})…")
    model = Qwen3ASRModel.from_pretrained(
        "Qwen/Qwen3-ASR-1.7B",
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs={"dtype": DTYPE, "device_map": "cuda"},
        max_inference_batch_size=1,
        max_new_tokens=1024,
        dtype=DTYPE,
        device_map="cuda",
    )
    print("Models loaded.")

    # Read audio metadata
    with wave.open(AUDIO_FILE, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()

    total_duration = n_frames / framerate
    frames_per_chunk = int(CHUNK_DURATION_SECS * framerate)
    n_chunks = math.ceil(n_frames / frames_per_chunk)
    print(f"Audio: {total_duration/60:.1f} min  |  {n_chunks} chunks × {CHUNK_DURATION_SECS//60} min")

    # Create/clear output files
    open(OUTPUT_SRT, "w", encoding="utf-8").close()
    open(OUTPUT_TXT, "w", encoding="utf-8").close()

    srt_index = 1
    total_segments = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(n_chunks):
            start_frame = i * frames_per_chunk
            end_frame = min(start_frame + frames_per_chunk, n_frames)
            offset_secs = start_frame / framerate

            chunk_path = os.path.join(tmpdir, "chunk.wav")
            extract_chunk(AUDIO_FILE, start_frame, end_frame, chunk_path,
                          n_channels, sampwidth, framerate)

            print(f"  [{i+1}/{n_chunks}] offset={offset_secs/60:.1f} min … ", end="", flush=True)

            try:
                results = model.transcribe(
                    chunk_path,
                    language="Cantonese",
                    return_time_stamps=True,
                )
                result = results[0]

                if result.time_stamps and result.time_stamps.items:
                    # Timestamps from library are relative to chunk start — add offset
                    segments = group_items_into_segments(
                        result.time_stamps.items, converter, offset_secs
                    )
                    srt_index = append_segments_to_files(
                        segments, OUTPUT_SRT, OUTPUT_TXT, srt_index
                    )
                    total_segments += len(segments)
                    print(f"{len(segments)} segments  |  text: {result.text[:40]!r}")
                else:
                    print(f"(no timestamps — text: {result.text[:40]!r})")
                    # Still save text-only fallback
                    txt = converter.convert(result.text).strip()
                    if txt:
                        with open(OUTPUT_TXT, "a", encoding="utf-8") as tf:
                            tf.write(txt + "\n")

            except Exception as e:
                print(f"ERROR: {e}")

            torch.cuda.empty_cache()

    print(f"\nDone. {total_segments} subtitle entries written.")
    print(f"  {OUTPUT_SRT}")
    print(f"  {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
