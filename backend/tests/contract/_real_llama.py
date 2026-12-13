"""The inputs of the minimal real-server contract (``test_real_llama_contract.py``).

The suite starts the real ``llama-server`` with the argv the CPU engine builds,
on a GGUF it generates: the ``gpt2`` architecture, random weights, the
tokenizer of ``models/ggml-vocab-gpt-2.gguf`` from the pinned llama.cpp
submodule, and Qwen2.5's chat template (``tests/fixtures/chat_templates``),
which declares tools. Nothing is downloaded and no model file is committed.

The output layer is built so that the model answers ``FORCED_TOKEN`` (a double
quote) whatever the prompt: random weights alone produce arbitrary bytes,
which llama-server's output parser may refuse, and a tool call constrained by
its grammar would never close its strings. With a double quote preferred,
every free string ends at once and a grammar-constrained call completes in a
few tokens.

``ERUDI_LLAMA_CONTRACT_SERVER`` names the ``llama-server`` binary. Unset, the
suite is skipped (only backend-ci's ubuntu leg provides it). Set, everything
else is required: a binary that is missing, or a llama.cpp source without the
vocabulary (a cached server restored without its submodule), fails the run
under its own name, never as a skip. ``ERUDI_LLAMA_CONTRACT_SOURCE`` points at
another checkout of llama.cpp than the submodule (a local run from a worktree
whose submodule is not initialised).
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBMODULE = REPO_ROOT / "backend" / "forks" / "llama-cpp"
VOCAB = Path("models") / "ggml-vocab-gpt-2.gguf"
CHAT_TEMPLATE = (
    REPO_ROOT / "backend" / "tests" / "fixtures" / "chat_templates" / "qwen2.5-instruct.jinja"
)
#: The token the generated model answers with (GPT-2's ``"``).
FORCED_TOKEN = '"'
SERVER_ENV = "ERUDI_LLAMA_CONTRACT_SERVER"
SOURCE_ENV = "ERUDI_LLAMA_CONTRACT_SOURCE"

#: The generated model: big enough for llama-server to load and answer,
#: small enough to build and run in seconds.
CONTEXT_LENGTH = 512
EMBEDDING = 64
HEADS = 4
BLOCKS = 2
FEED_FORWARD = 256


class ContractSetupError(Exception):
    """The run asked for the real server and cannot provide it."""


@dataclass(frozen=True)
class Inputs:
    server: Path
    vocab: Path
    source: Path


def contract_inputs(environ: Mapping[str, str]) -> Optional[Inputs]:
    """The binary and the vocabulary, or ``None`` when the run does not ask
    for the real server; ``ContractSetupError`` when it asks and one is missing."""
    server = environ.get(SERVER_ENV, "")
    if not server:
        return None
    source = Path(environ.get(SOURCE_ENV) or SUBMODULE)
    binary = Path(server)
    if not binary.is_file():
        raise ContractSetupError(
            f"{SERVER_ENV}={server}: no llama-server there (compile it with "
            f"scripts/dev/backend/build-llamacpp-cpu-*.sh)"
        )
    vocab = source / VOCAB
    if not vocab.is_file():
        raise ContractSetupError(
            f"{vocab} is missing: the llama.cpp submodule is not initialised "
            f"(git submodule update --init --depth 1 backend/forks/llama-cpp). A cached "
            f"llama-server without its submodule is a failure, never a skip."
        )
    return Inputs(server=binary, vocab=vocab, source=source)


_VERSION_COMMIT = re.compile(r"\bcommit ([0-9a-f]{7,40})\b")


def version_commit(output: str) -> Optional[str]:
    """The commit ``llama-server --version`` says it was built from."""
    found = _VERSION_COMMIT.search(output)
    return found.group(1) if found else None


def version_problem(output: str, commit: str) -> Optional[str]:
    """Why a server whose ``--version`` printed ``output`` is not a build of
    ``commit``, or ``None``."""
    built = version_commit(output)
    if built is None:
        return f"llama-server --version names no commit: {output.strip()[:200]!r}"
    if not commit.startswith(built):
        return (
            f"llama-server was built from commit {built}, the llama.cpp source is at "
            f"{commit[:12]}: a stale binary (rebuild it, or check the cache key)"
        )
    return None


def check_version(inputs: Inputs) -> None:
    """``ContractSetupError`` unless the binary is a build of the commit the
    llama.cpp source is checked out at."""
    try:
        commit = subprocess.run(
            ["git", "-C", str(inputs.source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
        result = subprocess.run(
            [str(inputs.server), "--version"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ContractSetupError(f"cannot compare the server with its source: {exc}") from exc
    problem = version_problem(result.stdout + result.stderr, commit)
    if problem is not None:
        raise ContractSetupError(problem)


def import_gguf(source: Path):
    """The ``gguf`` package: the installed one (Windows and Linux venvs carry
    it), else the copy in the llama.cpp source (``gguf-py``)."""
    try:
        import gguf
    except ImportError:
        sys.path.insert(0, str(source / "gguf-py"))
        import gguf
    return gguf


def build_gguf(inputs: Inputs, out: Path, *, seed: int = 0) -> Path:
    """A ``gpt2`` GGUF with random float32 weights and the vocabulary's
    tokenizer, at ``out``."""
    import numpy as np

    gguf = import_gguf(inputs.source)
    reader = gguf.GGUFReader(str(inputs.vocab))
    writer = gguf.GGUFWriter(str(out), "gpt2")
    writer.add_name("erudi-contract")
    writer.add_context_length(CONTEXT_LENGTH)
    writer.add_embedding_length(EMBEDDING)
    writer.add_feed_forward_length(FEED_FORWARD)
    writer.add_block_count(BLOCKS)
    writer.add_head_count(HEADS)
    writer.add_layer_norm_eps(1e-5)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_chat_template(CHAT_TEMPLATE.read_text(encoding="utf-8"))
    tokens: list = []
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        value_type = field.types[0]
        if value_type == gguf.GGUFValueType.ARRAY:
            values = field.contents()
            writer.add_array(key, values)
            if key == "tokenizer.ggml.tokens":
                tokens = list(values)
        else:
            writer.add_key_value(key, field.contents(), value_type)
    rng = np.random.default_rng(seed)

    def weights(*shape: int) -> "np.ndarray":
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    def ones(n: int) -> "np.ndarray":
        return np.ones(n, dtype=np.float32)

    def zeros(n: int) -> "np.ndarray":
        return np.zeros(n, dtype=np.float32)

    # numpy shapes are (rows, columns): the reverse of ggml's {ne0, ne1}.
    writer.add_tensor("token_embd.weight", weights(len(tokens), EMBEDDING))
    writer.add_tensor("position_embd.weight", weights(CONTEXT_LENGTH, EMBEDDING))
    # The final norm's weight is zero and its bias one: whatever the prompt,
    # the output layer sees the same all-ones vector, and the one row of
    # `output` that is not zero gives FORCED_TOKEN a logit of EMBEDDING.
    writer.add_tensor("output_norm.weight", zeros(EMBEDDING))
    writer.add_tensor("output_norm.bias", ones(EMBEDDING))
    output = np.zeros((len(tokens), EMBEDDING), dtype=np.float32)
    output[tokens.index(FORCED_TOKEN)] = 1.0
    writer.add_tensor("output.weight", output)
    for block in range(BLOCKS):
        prefix = f"blk.{block}"
        writer.add_tensor(f"{prefix}.attn_norm.weight", ones(EMBEDDING))
        writer.add_tensor(f"{prefix}.attn_norm.bias", zeros(EMBEDDING))
        writer.add_tensor(f"{prefix}.attn_qkv.weight", weights(3 * EMBEDDING, EMBEDDING))
        writer.add_tensor(f"{prefix}.attn_qkv.bias", zeros(3 * EMBEDDING))
        writer.add_tensor(f"{prefix}.attn_output.weight", weights(EMBEDDING, EMBEDDING))
        writer.add_tensor(f"{prefix}.attn_output.bias", zeros(EMBEDDING))
        writer.add_tensor(f"{prefix}.ffn_norm.weight", ones(EMBEDDING))
        writer.add_tensor(f"{prefix}.ffn_norm.bias", zeros(EMBEDDING))
        writer.add_tensor(f"{prefix}.ffn_up.weight", weights(FEED_FORWARD, EMBEDDING))
        writer.add_tensor(f"{prefix}.ffn_up.bias", zeros(FEED_FORWARD))
        writer.add_tensor(f"{prefix}.ffn_down.weight", weights(EMBEDDING, FEED_FORWARD))
        writer.add_tensor(f"{prefix}.ffn_down.bias", zeros(EMBEDDING))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out
