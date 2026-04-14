#!/bin/bash

# Define the cleanup function
cleanup() {
    echo -e "\n🛑 Gracefully shutting down Simulation Coordinator..."
    
    # Send SIGTERM to the specific child processes
    # The 2>/dev/null suppresses the default "Terminated" terminal spam
    if [ -n "$BACKEND_PID" ]; then
        kill -TERM $BACKEND_PID 2>/dev/null
    fi
    
    if [ -n "$FRONTEND_PID" ]; then
        kill -TERM $FRONTEND_PID 2>/dev/null
    fi
    
    # Wait for them to actually exit before closing the shell
    wait $BACKEND_PID $FRONTEND_PID 2>/dev/null
    
    echo "✅ System cleanly shut down."
    exit 0
}

# Trap SIGINT (Ctrl+C) and SIGTERM to trigger our cleanup function
# Note: We removed EXIT from the trap to prevent double-firing on manual close
trap cleanup SIGINT SIGTERM

echo "🚀 Starting Multi-Agent Emergency Response Coordinator..."

# ==========================================
# 1. BACKEND INITIALIZATION & BOOT (using uv)
# ==========================================
echo "➡️  Initializing and Booting Backend on port 8000..."
cd backend || exit

# If you are using pyproject.toml / uv.lock:
# uv sync

# If you are using standard requirements.txt:
# uv pip install -r requirements.txt

# Run uvicorn via uv in the background
uv run uvicorn api.main:app --reload --port 8000 &
BACKEND_PID=$!
cd ..


# ==========================================
# 2. FRONTEND BOOT (Vite/React)
# ==========================================
echo "➡️  Booting Frontend on port 3000..."
cd frontend || exit

npm run dev -- --port 3000 &
FRONTEND_PID=$!
cd ..

echo "✅ System running!"
echo "   - Frontend: http://localhost:3000"
echo "   - Backend:  http://localhost:8000"
echo "Press Ctrl+C to stop all services safely."

# Wait indefinitely; this keeps the script alive so the trap can catch Ctrl+C
wait
