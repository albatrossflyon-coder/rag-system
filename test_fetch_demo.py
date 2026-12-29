"""Test to demonstrate the bug in fetch_public_demo_data.py"""
import json
from unittest.mock import patch, MagicMock
from fetch_public_demo_data import fetch_remoteok

def test_fetch_remoteok_with_null_tags():
    """Test that fetch_remoteok handles tags=null without crashing.
    
    The bug: job.get('tags', []) returns None when tags is null,
    and ', '.join(None) raises TypeError.
    """
    # Mock response with a job that has tags=null
    mock_response = MagicMock()
    mock_response.json.return_value = [
        {
            'position': 'Test Job',
            'company': 'Test Co',
            'location': 'Remote',
            'url': 'http://example.com',
            'description': 'Test description',
            'tags': None  # This would cause a crash
        }
    ]
    mock_response.status_code = 200

    with patch('httpx.get', return_value=mock_response):
        result = fetch_remoteok()
        # If we get here without crash, the bug is fixed
        assert len(result) == 1, f"Expected 1 result, got {len(result)}"
        assert result[0]["text"] is not None, "Result text should not be None"
        # Check that tags handling didn't crash
        assert "Tags:" in result[0]["text"], "Output should contain Tags:"

if __name__ == "__main__":
    test_fetch_remoteok_with_null_tags()
    print("TEST PASSED")
