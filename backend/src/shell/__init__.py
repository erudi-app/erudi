"""The agent's shell: one ``bash(command)`` tool on a conversation's work
folder (#541).

* ``cow`` -- copy-on-write: a command runs on a mirror of the folder, its
  effects are measured, then applied journaled (moves as renames, what is
  destroyed or replaced to the Trash);
* ``session`` -- one bashkit instance per run of a turn, the mirror it runs
  on, the fallback mode when no mirror is possible, Stop;
* ``effects`` -- what the measured effects mean for the permissions: the
  rule keys they fall under, the card's sentences, Auto mode's paths;
* ``mirrors`` -- where the mirrors live, their deletion off the critical
  path, the start sweep;
* ``tool`` -- the LangChain tool and its permission step.
"""
