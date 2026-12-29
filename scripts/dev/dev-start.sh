#!/usr/bin/env bash
# dev-start.sh
# Starts the Erudi backend + Electron frontend in separate Terminal windows.
#
# Usage (from repo root):
#   bash scripts/dev/dev-start.sh

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BACKEND_PORT="${BACKEND_PORT:-27182}"

echo -e "${BLUE}Starting Erudi dev environment...${NC}"
echo -e "${YELLOW}Project root: $PROJECT_ROOT${NC}"
echo -e "${YELLOW}Backend port: $BACKEND_PORT${NC}"

# Prefer .venv over venv if both exist
if [ -f "$PROJECT_ROOT/backend/.venv/bin/activate" ]; then
    VENV_ACTIVATE="$PROJECT_ROOT/backend/.venv/bin/activate"
elif [ -f "$PROJECT_ROOT/backend/venv/bin/activate" ]; then
    VENV_ACTIVATE="$PROJECT_ROOT/backend/venv/bin/activate"
else
    echo "No virtual environment found. Run: bash scripts/dev/backend/setup-mac-silicon.sh"
    exit 1
fi

# Frontend deps
if [ ! -d "$PROJECT_ROOT/frontend/node_modules" ]; then
    echo -e "${YELLOW}Installing frontend dependencies...${NC}"
    cd "$PROJECT_ROOT/frontend" && npm install
fi

# Kill anything already on the port
if lsof -ti ":$BACKEND_PORT" >/dev/null 2>&1; then
    echo -e "${YELLOW}Killing process on port $BACKEND_PORT...${NC}"
    lsof -ti ":$BACKEND_PORT" | xargs kill -9 2>/dev/null || true
    sleep 1
fi

# The local API's session token (#89, backend/.env.example): the backend
# refuses every request without it, so both windows get the same one. Minted
# here for this run, and carried by two scripts in a folder of this run's own
# (mktemp -d: 0700, a fresh name nobody else can have prepared). Each script
# deletes itself once its shell has it open, and the last one out deletes the
# folder; a start that fails before the windows open deletes it here.
SESSION_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
umask 077
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/erudi-dev.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' ERR

# Backend script
BACKEND_SCRIPT="$WORK_DIR/backend.sh"
cat > "$BACKEND_SCRIPT" << BACKEND_EOF
#!/usr/bin/env bash
rm -f -- "\$0"; rmdir "$WORK_DIR" 2>/dev/null
cd "$PROJECT_ROOT/backend"
source "$VENV_ACTIVATE"
echo "Backend starting on port $BACKEND_PORT..."
ERUDI_SESSION_TOKEN=$SESSION_TOKEN PYTHONPATH=. uvicorn src.main:app --reload --port $BACKEND_PORT
BACKEND_EOF
chmod 700 "$BACKEND_SCRIPT"

# Frontend script
FRONTEND_SCRIPT="$WORK_DIR/frontend.sh"
cat > "$FRONTEND_SCRIPT" << FRONTEND_EOF
#!/usr/bin/env bash
rm -f -- "\$0"; rmdir "$WORK_DIR" 2>/dev/null
cd "$PROJECT_ROOT/frontend"
ERUDI_SESSION_TOKEN=$SESSION_TOKEN BACKEND_PORT=$BACKEND_PORT npm start
FRONTEND_EOF
chmod 700 "$FRONTEND_SCRIPT"

# Open terminals
osascript -e "tell application \"Terminal\" to do script \"$BACKEND_SCRIPT\""
sleep 3
osascript -e "tell application \"Terminal\" to do script \"$FRONTEND_SCRIPT\""
trap - ERR

echo -e "${GREEN}Done — two Terminal windows opened.${NC}"
