"""Fetch the pinned models of a real-server contract suite and print its
variables, one `NAME=value` per line (a workflow appends them to its
environment file):

    cd backend
    python -m tests.contract.real_servers fetch --server mlx --dir <folder>
    python -m tests.contract.real_servers fetch --server llama --dir <folder> \\
        --llama-server <llama-server> --e5-gguf <multilingual-e5-small-q8_0.gguf>

Each file is fetched from the Hub at its pinned revision and kept only with
its pinned content and size (`tests/quality/session/provision.py`): the chat
model of `tests/quality/models.json` (`_real_servers.CHAT_MODELS`), and for
MLX the e5 snapshot the embedding child serves (`E5_SNAPSHOT`). The e5 GGUF of
the llama-server embedding child is not downloaded: it is the one the
installers ship, built from that snapshot (`scripts/dev/backend/build_e5_gguf.py`).
Files already in place with their pinned content are not fetched again.
Exit 0 when done, 1 on a pin that does not match, 2 on a network failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tests.contract import _real_servers as real
from tests.quality.n1.plan import MODELS_FILE, load_models
from tests.quality.session.provision import (
    FileSpec,
    InfraError,
    ModelSpec,
    ProvisionError,
    fetch_pinned,
)

#: The e5 snapshot the MLX embedding child serves, at the revision every
#: Knowledge Base was embedded with (`build_e5_gguf.E5_SNAPSHOT_REVISION`),
#: with the files the app's gate requires (`embedding_model.REQUIRED_FILES`).
E5_SNAPSHOT = ModelSpec(
    key="multilingual-e5-small",
    repo="intfloat/multilingual-e5-small",
    revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
    files=(
        FileSpec(
            "config.json", None, size=655, git_blob="60a2a84020f1d74cc53ea9e8c4e91cf4af6c2b68"
        ),
        FileSpec(
            "model.safetensors",
            "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
            size=470641600,
        ),
        FileSpec(
            "1_Pooling/config.json",
            None,
            size=200,
            git_blob="acbd4014202bf4dbc6c03229bcbeef7c4feafb58",
        ),
        FileSpec(
            "tokenizer.json",
            "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            size=17082730,
        ),
        FileSpec(
            "tokenizer_config.json",
            None,
            size=443,
            git_blob="059214673d9d6d2ee319411e2ffec8c024b816d5",
        ),
        FileSpec(
            "special_tokens_map.json",
            None,
            size=167,
            git_blob="e0b1d18ecd0ae4ff1d47bd297d910c0cf83e504b",
        ),
        FileSpec(
            "sentencepiece.bpe.model",
            "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
            size=5069051,
        ),
    ),
    params_b=0.1,
    capabilities=frozenset(),
    catalog_link="intfloat/multilingual-e5-small",
    family="e5",
    legs=frozenset(),
    profiles=("default",),
    via="catalog",
)


def chat_model(server: str) -> ModelSpec:
    return load_models(MODELS_FILE)[real.CHAT_MODELS[server]]


def vision_model() -> ModelSpec:
    return load_models(MODELS_FILE)[real.VISION_MODEL]


def fetch(server: str, folder: Path, llama_server: str | None, e5_gguf: str | None) -> list:
    """Fetch the server's models into `folder`; return its variables."""
    chat = fetch_pinned(chat_model(server), folder)
    if server == "mlx":
        e5 = fetch_pinned(E5_SNAPSHOT, folder)
        return [(real.MLX_ENV["model"], chat), (real.MLX_ENV["embedding"], e5)]
    weights = next(f.name for f in chat_model(server).files if f.name.endswith(".gguf"))
    vision = fetch_pinned(vision_model(), folder)
    names = [f.name for f in vision_model().files]
    projector = next(n for n in names if n.startswith("mmproj"))
    vision_weights = next(n for n in names if n.endswith(".gguf") and n != projector)
    return [
        (real.LLAMA_ENV["server"], llama_server),
        (real.LLAMA_ENV["model"], chat / weights),
        (real.LLAMA_ENV["embedding"], e5_gguf),
        (real.LLAMA_ENV["vision_model"], vision / vision_weights),
        (real.LLAMA_ENV["mmproj"], vision / projector),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.contract.real_servers")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fetch", help="fetch the pinned models, print the variables")
    command.add_argument("--server", required=True, choices=sorted(real.CHAT_MODELS))
    command.add_argument("--dir", required=True, type=Path)
    command.add_argument("--llama-server", help="the llama-server binary (llama)")
    command.add_argument("--e5-gguf", help="the e5 Q8_0 GGUF the installers ship (llama)")
    args = parser.parse_args(argv)
    if args.server == "llama" and not (args.llama_server and args.e5_gguf):
        parser.error("--server llama needs --llama-server and --e5-gguf")
    try:
        variables = fetch(args.server, args.dir, args.llama_server, args.e5_gguf)
    except InfraError as exc:
        print(f"real servers: network failure: {exc}", file=sys.stderr)
        return 2
    except ProvisionError as exc:
        print(f"real servers: {exc}", file=sys.stderr)
        return 1
    for name, value in variables:
        print(f"{name}={Path(value).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
