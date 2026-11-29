"""Submission entry point for DASE7506 MP3 SQL Repair Agent."""
import json
from pathlib import Path
import sys

_SUBMISSION_DIR = str(Path(__file__).resolve().parent)
if _SUBMISSION_DIR not in sys.path:
    sys.path.insert(0, _SUBMISSION_DIR)

from sql_repair.agent import SQLRepairAgent


def create_agent(checkpoint=None):
    config = {}
    if checkpoint is not None:
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint config not found: {path}")
        config = json.loads(path.read_text(encoding="utf-8"))
    else:
        default_cfg = Path(__file__).with_name("config.json")
        if default_cfg.is_file():
            config = json.loads(default_cfg.read_text(encoding="utf-8"))
    return SQLRepairAgent(config=config)
