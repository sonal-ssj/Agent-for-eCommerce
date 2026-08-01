import json

MAX_LOOP_PER_TURN = 5
MAX_TOOL_CALLS = 5


class Budget:
    """Only the loop is budgeted. classify, retrieve, and respond have no
    back-edge and cannot run away, so counting them would mean re-tuning the
    limit every time a fixed node is added (system-design.md §4.4)."""

    def __init__(self) -> None:
        self._loops = 0
        self._tool_calls = 0
        self._seen: set[str] = set()

    def start_turn(self) -> None:
        self._loops = 0
        self._seen = set()

    def record_loop(self) -> None:
        self._loops += 1

    def record_tool_call(self) -> None:
        self._tool_calls += 1

    def record_proposal(self, tool: str, args: dict) -> bool:
        """Returns True if this exact proposal has already been made this turn."""
        key = f"{tool}:{json.dumps(args, sort_keys=True, default=repr)}"
        repeated = key in self._seen
        self._seen.add(key)
        return repeated

    @property
    def loop_exhausted(self) -> bool:
        return self._loops >= MAX_LOOP_PER_TURN

    @property
    def tools_exhausted(self) -> bool:
        return self._tool_calls >= MAX_TOOL_CALLS
