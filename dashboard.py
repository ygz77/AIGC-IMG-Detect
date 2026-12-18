"""Local TensorBoard with built-in plugins only (avoids duplicate nightly plugins)."""
from pathlib import Path

from absl import app
from tensorboard import default, main_lib, program


if __name__ == "__main__":
    main_lib.global_init()
    board = program.TensorBoard(plugins=default.get_static_plugins())
    logs = Path(__file__).resolve().parent / "logs"
    app.run(board.main, flags_parser=board.configure, argv=[
        "tensorboard", "--logdir", str(logs), "--host", "127.0.0.1",
        "--port", "6006", "--reload_interval", "5",
    ])
