"""Run one command and leave its exit code in a file. Launched by pipeline/jobs.py, never by hand.

    python pipeline/_exec.py <exit-file> -- <command> [args...]

A job's state has to survive the program that started it (the dashboard restarting, a terminal closing), and a
restarted program cannot ask the operating system for the exit code of a process it did not start. So the job
is this small wrapper: it runs the real command with the same output streams and, when the command ends,
writes its exit code to <exit-file>. "Finished, with this result" is then a fact on disk. If the wrapper is
killed (a cancel), no file is written, which is how a cancelled job is told from a finished one.

Standard library only, and run as a plain script (not `-m`) so it works from any working directory.
"""
import os
import subprocess
import sys


def main(argv) -> int:
    if len(argv) < 4 or argv[2] != "--":
        print("usage: _exec.py <exit-file> -- <command> [args...]", file=sys.stderr)
        return 2
    exit_file, command = argv[1], argv[3:]
    try:
        code = subprocess.call(command)
    except OSError as error:                      # the command itself could not be started
        print(f"could not start {command[0]}: {error}", file=sys.stderr)
        code = 127
    temporary = exit_file + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(str(code))
    os.replace(temporary, exit_file)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
