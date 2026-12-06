"""The two supported command-line entry points."""
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("Usage: flashengine {serve,benchmark} [model] [options]")
        return 0
    command = args.pop(0)
    if command == "serve":
        from scripts.openai_server import main as run
    elif command == "benchmark":
        from scripts.benchmark import main as run
    else:
        raise SystemExit(f"Unknown command: {command}; choose serve or benchmark")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
