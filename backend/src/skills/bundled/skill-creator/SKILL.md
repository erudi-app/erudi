---
name: skill-creator
description: Create a new skill, or improve one that is installed. Use when the user wants to turn a method, a template or what was just done into a skill, to write a SKILL.md, or to change a skill.
license: Apache-2.0
---

# Skill creator

A skill is a folder with a `SKILL.md`: a method you will follow later, in any conversation, when
a task matches its description. You write it in `/workspace`, the user reads it, then you ask to
install it.

## 1. Understand what it is for

Look at the conversation first: the steps done, the corrections the user made, the format they
wanted. Then ask only what is missing, in one message:

- What should the skill do, and when should it be used? With which words would they ask for it?
- What does a good result look like? Is there an example or a template?

Do not start writing before this is clear.

## 2. Write it

The name is made of small letters, digits and hyphens (`monthly-report`). Create
`/workspace/<name>/SKILL.md`:

```bash
mkdir -p monthly-report && cat > monthly-report/SKILL.md <<'EOF'
---
name: monthly-report
description: Write the team's monthly report from its notes. Use when the user asks for the monthly report, a summary of the month, or gives the notes of a month.
---

# Monthly report

1. Read every note the user gave.
2. Write the report with this template:

   # <Month> <Year>
   ## Results
   ## Problems
   ## Next month
3. Keep it under one page. Put figures in a table.
EOF
```

- **The description decides everything**: it is all you see before you open the skill. Say what it
  does AND when to use it, with the user's own words. One or two sentences; only the first 200
  characters are always shown.
- Write the body as instructions to yourself: numbered steps, short sentences, one example.
  Say why a rule matters rather than repeating MUST.
- Keep it under 150 lines. Put long material in `<name>/references/<topic>.md`, and say in
  `SKILL.md` when to read each file. The skill will be at `/erudi/skills/<name>/`.
- Write it in the user's language. Never put in it a password, a key or something the user would be
  surprised to find.

More advice: `cat /erudi/skills/skill-creator/references/writing.md`. Before adding a script:
`cat /erudi/skills/skill-creator/references/scripts.md`.

## 3. Check it with the user

Show the description and the steps in a few lines. Then try the skill on one real request: follow
what you wrote, step by step, and show the result. Fix what the user corrects, and try again. To
test it more: `cat /erudi/skills/skill-creator/references/testing.md`.

## 4. Install it

When the user is happy with it, run this on its own:

```bash
install-skill /workspace/monthly-report
```

The user is always asked to confirm. If they refuse, do not try again: ask what to change. The
skill works from their next message on; they can also start a message with `/monthly-report`.

## Improving a skill that is installed

`/erudi/skills` is read-only. Copy the skill, change the copy, check it, install it under the same
name: the previous version goes to the Trash.

```bash
cp -r /erudi/skills/monthly-report /workspace/monthly-report
```

Keep what works. Change the instruction that caused the problem, for every case like it and not only
for the example the user gave.
