"""Test setup shared by all the tests."""

import os

# LangGraph reads it once, when it is first imported: it must be set before
# the test modules import it. In strict mode, a checkpoint only reads back
# the types of the state's schema, as LangGraph will do by default.
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
