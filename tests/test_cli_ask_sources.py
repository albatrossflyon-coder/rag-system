"""Test for cmd_ask fault: crash when agent returns sources=None."""

import sys
from types import ModuleType
from argparse import Namespace
from unittest.mock import MagicMock

import cli


def _mock_mcp_server_with_state(state):
    """Create a monkeypatched mcp_server module with given agent state."""
    mcp_server = ModuleType('mcp_server')
    mcp_server._agent = MagicMock()
    mcp_server._agent.invoke = lambda x: state
    cli.mcp_server = mcp_server  # replace after import
    # Need to re-import approach - let's use monkeypatch pattern instead
    # Actually, let's just directly set the module attribute
    sys.modules['mcp_server'] = mcp_server


def test_cmd_ask_crashes_on_sources_none():
    """Fault: cmd_ask crashes when agent returns state with sources=None.
    
    The 'sources' key exists in the state dict with value None,
    causing ', '.join(None) to raise TypeError.
    """
    # Set up mock mcp_server
    mcp_server = ModuleType('mcp_server')
    mcp_server._agent = MagicMock()
    # State with sources explicitly set to None
    state = {'answer': 'Test answer', 'intent': 'test_intent', 'sources': None}
    mcp_server._agent.invoke = lambda x: state
    sys.modules['mcp_server'] = mcp_server
    
    ns = Namespace(question='test question', json=False)
    try:
        rc = cli.cmd_ask(ns)
        # If we get here without exception, the test passes
        assert rc == 0, f"Expected rc=0, got {rc}"
    except TypeError as e:
        # This is the bug: TypeError should not happen
        raise AssertionError(
            f"cmd_ask crashed with TypeError when agent returns sources=None: {e}\n"
            "The fault is in cli.py line ~115: ', '.join(state.get('sources', [])) "
            "fails when sources is None because dict.get() returns None "
            "when the key exists (unlike providing a default)."
        )


def test_cmd_ask_works_when_sources_missing():
    """cmd_ask should work when 'sources' key is missing from state.
    
    dict.get('sources', []) returns [] when key is missing, which is safe.
    """
    mcp_server = ModuleType('mcp_server')
    mcp_server._agent = MagicMock()
    state = {'answer': 'Test answer', 'intent': 'test_intent'}  # no 'sources' key
    mcp_server._agent.invoke = lambda x: state
    sys.modules['mcp_server'] = mcp_server
    
    ns = Namespace(question='test question', json=False)
    rc = cli.cmd_ask(ns)
    assert rc == 0, f"Expected rc=0, got {rc}"
