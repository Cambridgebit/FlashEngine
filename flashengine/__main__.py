"""The two supported command-line entry points."""
import sys


_COMMANDS = ("serve", "benchmark", "config", "generate", "start", "status", "stop")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("Usage: flashengine {" + ",".join(_COMMANDS) + "} [model] [options]")
        return 0
    command = args.pop(0)
    if command in ("serve", "benchmark"):
        # 原有直接脚本命令保持原参数面；统一入口的新子命令由 framework 分发。
        if command == "serve":
            from scripts.openai_server import main as run
        else:
            from scripts.benchmark import main as run
        return run(args)
    if command in ("config", "generate", "start", "status", "stop"):
        from scripts.framework import main as run
        return run([command, *args])
    raise SystemExit(f"Unknown command: {command}; choose {', '.join(_COMMANDS)}")


if __name__ == "__main__":
    raise SystemExit(main())
