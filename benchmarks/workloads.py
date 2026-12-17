"""Measure Symusic reads, REMI dataset writes and training in fresh processes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from functools import partial
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from timeit import repeat

from .tokenizers import FIXTURE_ROOT, MIDI_FIXTURES, read_midi

CORPUS = sorted(
    path
    for folder in ("MIDIs_one_track", "MIDIs_multitrack")
    for path in (FIXTURE_ROOT / folder).glob("*.mid")
    if path.name != "empty.mid"
)
WORD_LIMIT = 400
VOCAB_SIZE = 1024
TRAINERS = {
    "BPE": {
        "min_frequency": 2,
        "continuing_subword_prefix": "",
        "end_of_word_suffix": "",
    },
    "WordPiece": {
        "min_frequency": 2,
        "continuing_subword_prefix": "",
        "max_input_chars_per_word": WORD_LIMIT,
    },
    "Unigram": {
        "shrinking_factor": 0.75,
        "n_sub_iterations": 2,
        "max_piece_length": 16,
    },
}


def parse_midi(path: Path) -> tuple[str, dict[str, float]]:
    """Check path and buffer results, then time batches of warm reads in ms per call."""
    from symusic import Score

    from tests.tokenizer_parity import score_data

    read = partial(read_midi, path)
    parse = partial(Score.from_midi, path.read_bytes())
    fields = score_data(read())
    if fields != score_data(parse()):
        message = f"Path and buffer reads disagree for {path.name}"
        raise ValueError(message)
    # Discard the first batch for each entry point.
    times = {
        label: median(repeat(op, number=64, repeat=10)[1:]) * 1000 / 64
        for label, op in (("ms", read), ("from_bytes_ms", parse))
    }
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest(), times


def dataset(workers: int, root: Path) -> tuple[str, dict[str, float]]:
    """Time one dataset write and fingerprint every saved stream afterwards."""
    from miditok import REMI

    paths = CORPUS if root == FIXTURE_ROOT else sorted(root.rglob("*.mid"))
    tokenizer = REMI()
    with TemporaryDirectory() as output:
        start = perf_counter_ns()
        tokenizer.tokenize_dataset(
            paths,
            Path(output),
            parallel_workers_size=workers,
            verbose=False,
            save_programs=False,
        )
        elapsed = (perf_counter_ns() - start) / 1e6
        digest = hashlib.sha256()
        num_bytes = 0
        for path in paths:
            saved = Path(output) / path.relative_to(root).with_suffix(".json")
            streams = tokenizer.load_tokens(saved)
            if not isinstance(streams, list) or not streams:
                message = f"Expected per-track streams in {saved}"
                raise ValueError(message)
            digest.update(json.dumps([stream.ids for stream in streams]).encode())
            num_bytes += saved.stat().st_size
    return digest.hexdigest(), {"ms": elapsed, "output_mib": num_bytes / 1024**2}


def prepare_bars(path: Path) -> tuple[str, dict[str, float]]:
    """Verify the base vocabulary and bar strings before sharing one training input."""
    from miditok import REMI, TokTrainingIterator

    tokenizer = REMI()
    batches = list(TokTrainingIterator(tokenizer, CORPUS))
    lengths = [len(word) for batch in batches for word in batch]
    if not lengths or not all(batches) or max(lengths) > WORD_LIMIT:
        message = "Expected nonempty files with bars inside the WordPiece limit"
        raise ValueError(message)
    path.write_text(json.dumps(batches, ensure_ascii=False), encoding="utf-8")
    alphabet = [tokenizer[i] for i in range(len(tokenizer))]
    digest = hashlib.sha256(json.dumps(alphabet).encode())
    digest.update(path.read_bytes())
    return digest.hexdigest(), {"bars": len(lengths), "ids": sum(lengths)}


def train(model: str, bars: Path | None) -> tuple[str, dict[str, float]]:
    """Measure training on MIDI files or already segmented words, including peak RSS."""
    import resource
    import warnings

    from miditok import REMI, TokenizerConfig

    tokenizer = REMI(TokenizerConfig(encode_ids_split="no" if bars else "bar"))
    batches = json.loads(bars.read_bytes()) if bars else None
    # The reference warns about unsplit songs. These bars already fit WORD_LIMIT.
    if bars and model == "WordPiece":
        warnings.filterwarnings(
            "ignore", "miditok - tokenizer.train: you are training a WordPiece"
        )
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
    start = perf_counter_ns()
    tokenizer.train(
        VOCAB_SIZE,
        model,
        iterator=batches,
        files_paths=None if bars else CORPUS,
        **TRAINERS[model],
    )
    elapsed = (perf_counter_ns() - start) / 1e6
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
    if not tokenizer.is_trained or len(tokenizer) != VOCAB_SIZE:
        message = f"{model} did not reach {VOCAB_SIZE} entries"
        raise ValueError(message)

    # Unigram can reorder IDs. The 3.x MIDI pipeline also inserts Metaspace.
    digest = ""
    if bars and model != "Unigram":
        vocab = json.dumps(dict(tokenizer.vocab_model), sort_keys=True)
        digest = hashlib.sha256(vocab.encode()).hexdigest()
    return digest, {"ms": elapsed, "before_mib": before, "peak_mib": peak}


def measure(task: str, case: str, directory: Path) -> tuple[str, dict[str, float]]:
    """Run one workload in the selected Python installation."""
    if task == "parse":
        return parse_midi(Path(case))
    if task.startswith("dataset"):
        root = FIXTURE_ROOT if task == "dataset" else directory / "copies"
        return dataset(int(case), root)
    bars = directory / "bars.json"
    if task == "prepare":
        return prepare_bars(bars)
    return train(case, bars if task == "train_bars" else None)


def compare(args: argparse.Namespace, directory: Path) -> None:
    """Alternate installations, reject mismatched results and print medians."""
    environment = dict(
        os.environ,
        RAYON_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        TQDM_DISABLE="1",
    )
    cases = []
    if "parse" in args.only:
        cases.extend(("parse", str(path)) for path in MIDI_FIXTURES)
    if "dataset" in args.only:
        # Each 3.x worker gets whole copies at 2, 4 and 8 processes.
        for index, midi in product(range(8), CORPUS):
            target = directory / "copies" / str(index) / midi.relative_to(FIXTURE_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(midi, target)
        cases.extend(product(("dataset", "dataset_x8"), ("1", "2", "4", "8")))
    if "train" in args.only:
        cases.append(("prepare", "bars"))
        cases.extend(product(("train_bars", "train_midi"), TRAINERS))

    keys = "task case build runs ms from_bytes_ms before_mib peak_mib output_mib"
    writer: csv.DictWriter[str] = csv.DictWriter(
        sys.stdout, keys.split(), lineterminator="\n"
    )
    writer.writeheader()
    expected = {}
    for task, case in cases:
        builds = {"3.x": args.reference, "4.x": sys.executable}
        if task == "parse" and args.no_ipo:
            builds["4.x-no-ipo"] = args.no_ipo
        samples = defaultdict(list)
        command = ["-m", "benchmarks.workloads", "--measure", task, case, directory]
        for trial in range(1 if task == "prepare" else args.runs):
            for build in reversed(builds) if trial % 2 else builds:
                output = subprocess.check_output(  # noqa: S603
                    [builds[build], *command, build[0]], env=environment
                )
                # The reference trainer can write progress messages to stdout.
                digest, metrics = json.loads(output.splitlines()[-1])
                key = (task, "" if task.startswith("dataset") else case)
                if expected.setdefault(key, digest) != digest:
                    message = f"Mismatch for {task} {case} in {build}"
                    raise ValueError(message)
                samples[build].append(metrics)
        if task == "prepare":
            metrics = samples["3.x"][0]
            sys.stderr.write(
                f"{len(CORPUS)} files, {metrics['bars']} bars, {metrics['ids']} IDs\n"
            )
            continue
        for build, values in samples.items():
            row = {k: round(median(v[k] for v in values), 5) for k in values[0]}
            writer.writerow(
                dict(
                    task=task, case=Path(case).stem, build=build, runs=args.runs, **row
                )
            )
        sys.stdout.flush()


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--measure":
        if version("miditok").split(".")[0] != sys.argv[5]:
            message = f"Expected MidiTok {sys.argv[5]}.x in {sys.executable}"
            raise ValueError(message)
        json.dump(measure(sys.argv[2], sys.argv[3], Path(sys.argv[4])), sys.stdout)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("reference", help="Python with MidiTok 3 installed")
        parser.add_argument(
            "--no-ipo", help="Python with Symusic 0.7 built without IPO"
        )
        parser.add_argument("--runs", type=int, default=5)
        tasks = ("parse", "dataset", "train")
        parser.add_argument("--only", choices=tasks, nargs="+", default=tasks)
        args = parser.parse_args()
        if args.runs < 1:
            parser.error("--runs must be positive")
        with TemporaryDirectory() as directory:
            compare(args, Path(directory))
