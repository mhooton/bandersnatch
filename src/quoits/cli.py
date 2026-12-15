"""The ``quoits`` command, which hands over to one module for each job."""

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

from quoits import __version__

HERE = Path(__file__).resolve().parent

COMMANDS = {
    "run": ("quoits.run", "process a night"),
    "batch": (None, "process many nights"),
    "example": ("quoits.example", "make a synthetic night to practise on"),
    "cameras": (None, "list the cameras included, or print one's file"),
    "plot": ("quoits.plot_differential_lc", "plot a light curve"),
    "juliet": ("quoits.create_juliet_lc", "write a light curve for juliet"),
    "precision": ("quoits.precision_plots", "compare precision with brightness"),
}


def usage():
    lines = ["usage: quoits <command> [options]", "", "commands:"]
    lines += [f"  {name:<10} {text}" for name, (_, text) in COMMANDS.items()]
    lines += ["", "quoits <command> --help describes each one.",
              "Documentation: https://quoits.readthedocs.io"]
    return "\n".join(lines)


def cameras(args):
    """List the camera files that come with quoits, or print one."""
    files = {path.stem: path for path in sorted((HERE / "cameras").glob("*.yaml"))}
    if not args:
        print("Cameras included:", *files, sep="\n  ")
        print("\nTo change one, save a copy in your configs folder and edit it:\n"
              "  quoits cameras WFC > WFC.yaml")
        return 0
    if len(args) > 1 or args[0] not in files:
        print("usage: quoits cameras [name]\n\nname is one of: "
              + ", ".join(files))
        return 0 if args[0] in ("-h", "--help") else 2
    print(files[args[0]].read_text(), end="")
    return 0


def batch(args):
    """Run the batch script with the Python that quoits is installed in."""
    return subprocess.call(
        ["bash", str(HERE / "batch_run.sh"), *args],
        env={**os.environ, "QUOITS_PYTHON": sys.executable})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0
    if argv[0] == "--version":
        print(f"quoits {__version__}")
        return 0

    command, args = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"quoits has no command called {command!r}.\n\n{usage()}",
              file=sys.stderr)
        return 2
    if command == "cameras":
        return cameras(args)
    if command == "batch":
        return batch(args)

    try:
        module = import_module(COMMANDS[command][0])
    except ModuleNotFoundError as exc:
        if command == "precision" and exc.name in ("pandas", "mphot"):
            print(f"quoits precision needs {exc.name}. Install it with:\n"
                  f'  pip install "quoits[precision]"', file=sys.stderr)
            return 1
        raise
    sys.argv = [f"quoits {command}", *args]
    return module.main()
