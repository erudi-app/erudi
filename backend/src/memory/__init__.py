"""What Erudi keeps from one answer to another, as files (#578).

One memory is one ``.md`` file whose first line is its title, in one of two
folders of the agent's home: ``memory`` (the global memory, shared by the
conversations) and ``conversations/<workdir_id>/notes`` (one conversation's
notes).

* ``files`` -- the files themselves: the only module that touches them;
* ``access`` -- which of the two a conversation reads and writes;
* ``index`` -- the titles a turn's system prompt carries;
* ``shelf`` -- the agent's side: the read-only ``/erudi`` folders of its
  shell and the commands ``remember``, ``note`` and ``forget``.

"Memory" is this feature here; the computer's memory is ``src.engines``'
(``memory_brake``, ``memory_pressure``).
"""
