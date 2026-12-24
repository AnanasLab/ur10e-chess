"""Client transport only. No local models, image data or robot RPC."""
import argparse
import os
import shlex
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="play", allow_abbrev=False, description="Игровой цикл на robot-lab.")
    parser.add_argument("--observe", action="store_true", help="Проверка без движения")
    parser.add_argument("--speed", metavar="СМ/С", type=float, help="Скорость TCP до 40 см/с, по умолчанию 30")
    parser.add_argument("--moderate", action="store_true", help="По умолчанию 40 см/с и 1 м/с²")
    group = parser.add_mutually_exclusive_group()
    for game in (6, 11):
        group.add_argument(f"--replay-{game}", dest="game", action="store_const", const=game,
                           help=f"Партия {game} за обе стороны с записью")
    parser.add_argument("--resume", action="store_true", help="Продолжить повтор по доске и часам")
    parser.add_argument("--moves", metavar="N", type=int,
                        help="Завершить сеанс после N ходов робота. В повторе считаются обе стороны по одному полуходу.")
    parser.add_argument("--record", action="store_true", help="Запись камер на сервере")
    opts = parser.parse_args()
    if opts.speed is not None and not 0 < opts.speed <= 40:
        parser.error("Скорость TCP должна быть больше 0 и не выше 40 см/с")
    if opts.resume and not opts.game:
        parser.error("--resume применяется только при повторе партии")
    if opts.moves is not None and opts.moves < 1:
        parser.error("--moves требует целое число от 1")
    args = ["--observe"] if opts.observe else ["--play"]
    if opts.game:
        args.append(f"--replay-{opts.game}")
    if opts.speed is not None:
        args += ["--speed", str(opts.speed)]
    if opts.moves is not None:
        args += ["--moves", str(opts.moves)]
    for opt in ("moderate", "record", "resume"):
        if getattr(opts, opt):
            args.append("--" + opt)
    if Path(__file__).with_name("on-stand").is_file() and sys.platform == "linux":
        server = Path(__file__).resolve().with_name("on-stand")
        os.execv(server, [str(server), *args])
    # A foreground terminal forwards Ctrl+C and hangup to the server session.
    cmd = "exec ~/chess-play/current/on-stand " + shlex.join(args)
    os.execvp("ssh", ["ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                      "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3",
                      "robot-lab", cmd])


if __name__ == "__main__":
    main()
