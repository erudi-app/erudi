"""Cloud models (#901): what talks to a provider.

A provider speaks one of two protocols (OpenAI-compatible, Anthropic-compatible)
at an address the user typed. Nothing here knows a provider by name.

* ``address``: which addresses are accepted, and what they reach;
* ``http``: the HTTP clients every request to a provider goes through;
* ``failures``: what went wrong, in the app's words;
* ``listing``: the models a provider offers;
* ``keys``: the providers' keys, in the system's credential store;
* ``reachability``: whether a provider answers, for the model picker.
"""
