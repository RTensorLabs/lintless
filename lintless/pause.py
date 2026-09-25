"""Pause / resume support for Hugging Face training — same behaviour as FLAME's Rust trainer.

* Ctrl+C (or SIGTERM/SIGBREAK at shutdown): finish the current step, save a checkpoint, exit.
  A second Ctrl+C quits immediately without saving.
* ``--max-minutes N``: stop (with a checkpoint) before N minutes are used up.
* A file named ``PAUSE`` in the output directory: stop at the next step (the file is removed).
* Every ``checkpoint_minutes``: save a checkpoint anyway (protection against crashes/sleep).

Resuming = running the same command again: the trainer continues from the newest
``checkpoint-*`` directory with the same optimizer, scheduler, RNG and data position.
"""
from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

from transformers import TrainerCallback


class PauseControl(TrainerCallback):
    def __init__(self, output_dir: str, max_minutes: float | None, checkpoint_minutes: float = 10.0):
        self.pause_file = Path(output_dir) / "PAUSE"
        self.deadline = time.time() + max_minutes * 60 if max_minutes else None
        self.checkpoint_secs = checkpoint_minutes * 60
        self.last_save = time.time()
        self.interrupts = 0
        self.stop_reason: str | None = None
        self.step_secs = 0.0
        self._step_start = None
        for sig in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
            if hasattr(signal, sig):
                try:
                    signal.signal(getattr(signal, sig), self._handle)
                except (ValueError, OSError):
                    pass

    def _handle(self, signum, frame):
        self.interrupts += 1
        if self.interrupts == 1:
            print("\n[lintless] stop requested — finishing this step and saving a checkpoint… "
                  "(press Ctrl+C again to quit WITHOUT saving)", file=sys.stderr, flush=True)
        else:
            print("\n[lintless] second Ctrl+C: exiting without saving.", file=sys.stderr, flush=True)
            raise KeyboardInterrupt

    def on_step_begin(self, args, state, control, **kw):
        self._step_start = time.time()

    def on_step_end(self, args, state, control, **kw):
        if self._step_start:
            dt = time.time() - self._step_start
            self.step_secs = dt if not self.step_secs else 0.9 * self.step_secs + 0.1 * dt
        reason = None
        if self.interrupts:
            reason = "Ctrl+C / shutdown signal"
        elif self.pause_file.exists():
            self.pause_file.unlink(missing_ok=True)
            reason = "PAUSE file found"
        elif self.deadline and time.time() + 2 * self.step_secs + 60 >= self.deadline:
            reason = "time budget (--max-minutes) reached"
        if reason:
            self.stop_reason = reason
            control.should_save = True
            control.should_training_stop = True
        elif time.time() - self.last_save >= self.checkpoint_secs:
            control.should_save = True
        return control

    def on_save(self, args, state, control, **kw):
        self.last_save = time.time()
