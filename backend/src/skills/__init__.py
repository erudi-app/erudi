"""The agent's skills (#542): folders that hold a method, in the Agent Skills format.

* ``manifest`` reads a ``SKILL.md`` however it was written;
* ``library`` is the only module that touches the skills folder: what it
  holds, the built-in skill, installing, removing;
* ``package`` reads a folder or a zip to install, within bounds;
* ``index`` is the section of the system prompt; ``forced`` what ``/name``
  puts before a question;
* ``shelf`` is their part of the shell: the folders to read, and
  ``install-skill``.
"""
