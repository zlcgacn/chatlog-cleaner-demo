"""Install the optional AI checkpoint, or locate it without network access."""

import argparse
import os
from pathlib import Path

MODEL_REPO = "lmstudio-community/Qwen3.5-4B-GGUF"
MODEL_FILE = "Qwen3.5-4B-Q4_K_M.gguf"
MODEL_REVISION = "e52a809eba94f740f51bdd80a73f189d06ac9347"


class ModelUnavailable(RuntimeError):
    """The optional model or its runtime is not installed."""


def _hub():
    try:
        import huggingface_hub
    except ImportError as exc:
        raise ModelUnavailable("Install the optional dependencies with: pip install '.[ai]'") from exc
    return huggingface_hub


def install_ai_model(directory=None):
    """Download just the pinned GGUF weight file with Hugging Face Hub."""
    return Path(
        _hub().hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            revision=MODEL_REVISION,
            local_dir=directory,
            token=False,
        )
    )


def local_model_path():
    configured = os.environ.get("CHATLOG_CLEANER_MODEL")
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CHATLOG_CLEANER_MODEL does not name a file: {path}")
        return path

    hub = _hub()
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return Path(
            hub.hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                revision=MODEL_REVISION,
                local_files_only=True,
                token=False,
            )
        )
    except LocalEntryNotFoundError as exc:
        raise ModelUnavailable(
            "Model weights are missing. Run chatlog-cleaner-install-ai first."
        ) from exc


def main():
    parser = argparse.ArgumentParser(
        description="Install Qwen3.5-4B for optional AI parsing (about 2.71 GB)."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Download to this directory instead of the Hugging Face cache.",
    )
    args = parser.parse_args()
    try:
        model = install_ai_model(args.model_dir)
    except Exception as exc:
        parser.exit(1, f"Model installation failed. {exc}\n")
    print(model)
    if args.model_dir is not None:
        print("Set CHATLOG_CLEANER_MODEL to this path before using AI mode.")
