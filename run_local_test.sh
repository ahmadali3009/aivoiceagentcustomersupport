#!/usr/bin/env bash
# Run the BioHealth voice agent and the Streamlit test UI side by side.
# Usage: bash run_local_test.sh

set -e

VENV_PYTHON=".venv/bin/python"
if [ ! -f "$VENV_PYTHON" ]; then
    VENV_PYTHON="python"
fi

if command -v tmux &>/dev/null; then
    SESSION="biohealth"
    tmux new-session -d -s "$SESSION" -x 220 -y 50

    # Left pane: agent
    tmux send-keys -t "$SESSION:0.0" "$VENV_PYTHON agent.py dev" Enter

    # Right pane: Streamlit UI
    tmux split-window -h -t "$SESSION:0"
    tmux send-keys -t "$SESSION:0.1" "$VENV_PYTHON -m streamlit run local_test.py" Enter

    tmux select-pane -t "$SESSION:0.0"
    echo "Opened tmux session '$SESSION'. Attach with: tmux attach -t $SESSION"
    tmux attach -t "$SESSION"
else
    echo "tmux not found. Starting Streamlit UI in this terminal."
    echo ""
    echo "──────────────────────────────────────────────────"
    echo "  Open a second terminal and run:"
    echo "    $VENV_PYTHON agent.py dev"
    echo "──────────────────────────────────────────────────"
    echo ""
    $VENV_PYTHON -m streamlit run local_test.py
fi
