#!/usr/bin/env python3
"""Transcribe anonymized enrollment utterances that have no ASR text yet.

The trial ASR texts already cover every official trial utterance. The plan's
text condition also needs the anonymized enrollment utterances: the text
attacker reads those for enrollment, and Track 2 cross-recording uses some of
them as test utterances. This script writes only the missing ones.

Track 1 uses the challenge wav2vec2 model in the VoicePrivacy 2026 exp/asr
directory. Track 2 uses openai/whisper-large-v3, with the language taken from
the dataset. An existing output line is skipped, so the script can be restarted.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
VPC = Path(__import__("os").environ.get("LOCAL_VPC", ROOT.parent / "Voice-Privacy-Challenge-2026"))
sys.path.insert(0, str(ROOT / "scripts"))
from selected_systems import selection  # noqa: E402


PREFIX = ""


def log(message: str) -> None:
    print(f"{PREFIX}{message}", flush=True)


def read_scp(path: Path) -> dict[str, Path]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt, wav = line.split(maxsplit=1)
        audio = Path(wav)
        rows[utt] = audio if audio.is_absolute() else VPC / audio
    return rows


def read_text(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        utt, _, text = line.partition(" ")
        rows[utt] = text
    return rows


def write_text(path: Path, rows: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{utt} {rows[utt]}\n" for utt in sorted(rows))
    path.write_text(body, encoding="utf-8")


def cross_utts(lang: str, split: str) -> set[str]:
    name = "libri" if lang == "libri" else lang
    path = ROOT / "data" / f"{name}_{split}_trials_mixed" / "trials_cross"
    if not path.is_file():
        path = VPC / "data" / f"{name}_{split}_trials_mixed" / "trials_cross"
    if not path.is_file():
        return set()
    return {line.split()[1] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def jobs(system: str | None):
    track1, track2 = selection(system)
    for item in track1:
        old, new = item["source_suffix"], item["suffix"]
        for split in ("dev", "test"):
            yield {
                "model": "wav2vec2",
                "language": "en",
                "label": f"track1 {new} libri_{split}",
                "enroll": VPC / "data" / f"libri_{split}_enrolls_{old}" / "wav.scp",
                "trial_audio": VPC / "data" / f"libri_{split}_trials_mixed_{old}" / "wav.scp",
                "trial_text": VPC / "exp" / "asr" / f"libri_{split}_asr_{old}" / "text",
                "cross_lang": "libri",
                "split": split,
                "out": ROOT / "exp" / "asr" / f"libri_{split}_enrolls_asr_{new}" / "text",
            }
    for item in track2:
        old, new = item["source_suffix"], item["suffix"]
        for lang in ("en", "de", "es", "fr"):
            for split in ("dev", "test"):
                yield {
                    "model": "whisper",
                    "language": lang,
                    "label": f"track2 {new} {lang}_{split}",
                    "enroll": VPC / "data" / f"{lang}_{split}_enrolls_{old}" / "wav.scp",
                    "trial_audio": VPC / "data" / f"{lang}_{split}_trials_mixed_{old}" / "wav.scp",
                    "trial_text": VPC / "exp" / "openai" / "whisper-large-v3" / f"{lang}_{split}_asr_{old}" / "text",
                    "cross_lang": lang,
                    "split": split,
                    "out": ROOT / "exp" / "openai" / "whisper-large-v3" / f"{lang}_{split}_enrolls_asr_{new}" / "text",
                }


def pending(job: dict) -> list[tuple[str, Path]]:
    enroll = read_scp(job["enroll"])
    trial_audio = read_scp(job["trial_audio"])
    already = set(read_text(job["trial_text"]))
    needed = set(enroll) | (cross_utts(job["cross_lang"], job["split"]) - already)
    done = set(read_text(job["out"]))
    missing = []
    absent = []
    for utt in sorted(needed - done):
        audio = enroll.get(utt) or trial_audio.get(utt)
        if audio is None or not audio.is_file():
            absent.append(utt)
            continue
        missing.append((utt, audio))
    if absent:
        raise FileNotFoundError(f"{job['label']}: {len(absent)} utterances have no audio, e.g. {absent[:3]}")
    return missing


class Wav2Vec2:
    def __init__(self, device: str):
        from speechbrain.inference.ASR import EncoderASR
        source = VPC / "exp" / "asr"
        here = Path.cwd()
        try:
            # hyperparams.yaml stores the wav2vec2 download next to this checkpoint
            import os
            os.chdir(VPC)
            self.model = EncoderASR.from_hparams(
                source=str(source),
                hparams_file="hyperparams.yaml",
                savedir=str(source),
                run_opts={"device": device},
            )
        finally:
            os.chdir(here)
        self.device = device

    def transcribe(self, pairs: list[tuple[str, Path]]) -> list[str]:
        wavs = []
        for _, audio in pairs:
            signal, sample_rate = torchaudio.load(str(audio))
            wavs.append(self.model.audio_normalizer(signal.squeeze(), sample_rate))
        batch = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True, padding_value=0.0)
        lengths = torch.tensor([wav.shape[0] / batch.shape[1] for wav in wavs])
        predicts, _ = self.model.transcribe_batch(batch.to(self.device), lengths.to(self.device))
        return [str(text) for text in predicts]


class Whisper:
    def __init__(self, device: str):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            "openai/whisper-large-v3", torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
        )
        model.to(device)
        processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=device,
        )
        self.chunk_length_s = 30

    def transcribe(self, pairs: list[tuple[str, Path]], language: str) -> list[str]:
        import wave
        short, long_index = [], []
        for index, (_, audio) in enumerate(pairs):
            try:
                with wave.open(str(audio), "rb") as handle:
                    duration = handle.getnframes() / handle.getframerate()
            except wave.Error:
                duration = self.chunk_length_s + 1
            (long_index if duration > self.chunk_length_s else short).append(index)
        texts = [""] * len(pairs)
        kwargs = {"language": language}
        if short:
            files = [str(pairs[index][1]) for index in short]
            predicts = self.pipe(files, batch_size=len(files), generate_kwargs=kwargs)
            if isinstance(predicts, dict):
                predicts = [predicts]
            for index, predict in zip(short, predicts):
                texts[index] = str(predict["text"])
        for index in long_index:
            predict = self.pipe(
                str(pairs[index][1]),
                chunk_length_s=self.chunk_length_s,
                stride_length_s=5,
                ignore_warning=True,
                generate_kwargs=kwargs,
            )
            texts[index] = str(predict["text"])
        return texts


def run_job(job: dict, model, batch_size: int, limit: int | None) -> None:
    todo = pending(job)
    if limit is not None:
        todo = todo[:limit]
    log(f"{job['label']}: {len(todo)} utterances -> {job['out'].relative_to(ROOT)}")
    if not todo:
        return
    rows = read_text(job["out"])
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        if job["model"] == "wav2vec2":
            texts = model.transcribe(batch)
        else:
            texts = model.transcribe(batch, job["language"])
        for (utt, _), text in zip(batch, texts):
            rows[utt] = text
        write_text(job["out"], rows)
        log(f"  {min(start + batch_size, len(todo))}/{len(todo)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default=None, help="overrides configs/systems.json select")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="transcribe at most this many utterances per dataset")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--shard", default="", help="K/N, this process handles jobs where index %% N == K")
    args = parser.parse_args()
    if not VPC.is_dir():
        raise SystemExit(f"LOCAL_VPC does not exist: {VPC}")

    global PREFIX
    if args.shard:
        shard, total_shards = (int(part) for part in args.shard.split("/"))
        if total_shards < 1 or not 0 <= shard < total_shards:
            raise SystemExit(f"invalid shard {args.shard}")
        PREFIX = f"[gpu {args.shard}] "
    else:
        shard, total_shards = 0, 1

    work = [job for index, job in enumerate(jobs(args.system)) if index % total_shards == shard]
    total = 0
    for job in work:
        count = len(pending(job) if args.limit is None else pending(job)[:args.limit])
        total += count
        if args.dry_run:
            log(f"{job['label']}: {count}")
    if args.dry_run:
        log(f"{total} utterances")
        return

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    log(f"device {device}")
    wav2vec2 = Whisper_model = None
    for job in work:
        if args.limit is None and not pending(job):
            log(f"{job['label']}: complete")
            continue
        if job["model"] == "wav2vec2":
            if wav2vec2 is None:
                log("load wav2vec2")
                wav2vec2 = Wav2Vec2(device)
            run_job(job, wav2vec2, args.batch_size, args.limit)
        else:
            if Whisper_model is None:
                log("load whisper-large-v3")
                Whisper_model = Whisper(device)
            run_job(job, Whisper_model, args.batch_size, args.limit)
    log("transcription finished")


if __name__ == "__main__":
    main()
