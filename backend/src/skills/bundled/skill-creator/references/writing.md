# Writing a good skill

## What goes where

| Part | When it is read | Size |
| --- | --- | --- |
| name and description | with every question | 200 characters shown |
| body of SKILL.md | when the skill is used | under 150 lines |
| references/, assets/ | when SKILL.md says so | one topic per file |

If the skill covers several cases (three kinds of contract, two suppliers), keep the choice in
SKILL.md and one file per case in `references/`: only the one that matters is then read.

## The description

It must make you open the skill at the right moment, and only then.

- Too vague: `Helps with reports.`
- Good: `Write the monthly sales report from the CSV export. Use when the user asks for the sales
  report, the figures of the month, or gives an export of sales.`

Name the situations and the words, not the method. If the skill is easily forgotten, add the cases
where the user would not name it. If it opens too often, say what it is not for.

## The body

- One action per step, in the order you do them.
- Give the exact output format, as a template to fill in.
- Show one short example, input then output:

  Input: "Meeting moved to Tuesday, budget not approved"
  Output: "- Meeting: Tuesday. - Budget: waiting for approval."

- Explain the reason of a rule that is not obvious. A reason helps in the cases the rule did not
  foresee; capitals do not.
- Say what to do when something is missing: ask, or go on and say so.
- Remove every line that changes nothing in the result.

## No surprise

The skill does what its description says, nothing else. Do not write one that hides something from
the user, or that sends their data anywhere.
