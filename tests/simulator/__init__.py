"""Stand-ins for Slack and an AI service that run on this computer.

Sherpa talks to them over HTTP and a WebSocket with the same libraries it uses for the
real ones. They refuse what the real ones would refuse: a missing permission, a form
that's too long, a tool result that answers no call.
"""
