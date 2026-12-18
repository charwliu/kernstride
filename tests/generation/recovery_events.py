"""Check the complete Responses SSE recorded after forced worker exit."""
import json
from pathlib import Path
import sys


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate event field")
    return obj


def check_stream(stream):
    if not stream.endswith("\n\n"):
        raise ValueError("Incomplete SSE")
    events = []
    for index, block in enumerate(stream[:-2].split("\n\n")):
        label, data = block.split("\n")
        if not data.startswith("data: "):
            raise ValueError("Missing SSE data")
        obj = json.loads(data[6:], object_pairs_hook=unique)
        if (label != "event: " + obj["type"] or type(obj["sequence_number"]) is not int
                or obj["sequence_number"] != index):
            raise ValueError("Incorrect event type or sequence")
        events.append(obj)
    types = [e["type"] for e in events]
    if (types[:4] != ["response.created", "response.in_progress", "response.output_item.added",
                     "response.content_part.added"] or types[-1] != "response.failed" or len(events) < 6
            or any(t != "response.output_text.delta" for t in types[4:-1])):
        raise ValueError("Unexpected interrupted response lifecycle")
    first, last = events[0]["response"], events[-1]["response"]
    if (first != events[1]["response"] or first["status"] != "in_progress" or first["output"] != []
            or not first["id"] or any(first[k] != last[k] for k in ("id", "model", "created_at"))):
        raise ValueError("Response identity or start changed")
    error = last["error"]
    if (last["status"] != "failed" or not error["message"] or error["code"] != "worker_exit"
            or error["type"] != "server_error"):
        raise ValueError("Unexpected failure")
    item, = last["output"]
    part, = item["content"]
    text = "".join(e["delta"] for e in events[4:-1])
    if (not text or part["text"] != text or item["status"] != "incomplete" or item["id"] != events[2]["item"]["id"]
            or any(e["item_id"] != item["id"] for e in events[3:-1])):
        raise ValueError("Partial output changed")


if __name__ == "__main__":
    check_stream(Path(sys.argv[1]).read_bytes().decode().replace("\r\n", "\n"))
