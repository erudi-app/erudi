# Scripts in a skill

Add a script only when the same computation comes back every time and must be exact (totals, a
conversion, a check). For anything else, instructions are enough.

Put it in `<name>/scripts/` and give the exact command in SKILL.md:

```bash
bash /erudi/skills/<name>/scripts/check.sh /workspace/report.md
cp /workspace/sales.csv /workspace/input.csv && python3 /erudi/skills/<name>/scripts/totals.py
```

## What works

Scripts run in the app's own shell, not in the computer's:

- `bash` with the usual commands: grep, sed, awk, sort, cut, jq...
- `python3`, a small built-in Python: the language and a few modules (json, csv, re, math, datetime,
  collections, itertools, pathlib). It gets no argument and no standard input: a script opens files at
  fixed paths, such as `/workspace/input.csv`, and prints its result.
- Files in `/workspace` (read and write), the skill's own files and `/erudi/attachments` (read only).

## What does not

- Installing or importing packages (no pip, npm, requests, pandas, openpyxl).
- The network: no download, no API.
- Node, Ruby, compiled programs, any program installed on the computer.
- Running a script by its path alone: always write `bash` or `python3` before it.
- More than 30 seconds in one command.

To read a PDF, a Word or an Excel file, use the command `doc <file>`; its output can go to a file that a script reads.
Always run the script once in `/workspace` before installing the skill.
