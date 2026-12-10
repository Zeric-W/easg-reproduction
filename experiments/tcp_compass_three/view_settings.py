"""Read the frozen run's image contract before building any policy inputs."""
import json
from pathlib import Path

contract = Path(__file__).with_name("eval_contract.json")
MODE = json.loads(contract.read_text()).get("wrist_view", "tcp-compass-three") if contract.exists() else "tcp-compass-three"
VIEWS = {
    "tcp-compass-two": ["external", "wrist_tcp_axes"],
    "tcp-compass-three": ["external", "wrist_tcp_axes", "raw_wrist"],
}[MODE]
