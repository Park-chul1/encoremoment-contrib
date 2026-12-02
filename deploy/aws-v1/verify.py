"""Verify the deployed smoke's unique FINALs on a separate, TLS-verified RDS connection."""

import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    result = json.loads(Path(sys.argv[1]).read_text())
    sid = result["session_id"]
    expected = sorted(result["final_event_ids"])
    if not expected or len(set(expected)) != len(expected) or result["model"] != "ast-lora":
        raise SystemExit("Smoke returned no unique AST FINAL events")
    sql = """SELECT json_build_object(
      'tls', (SELECT ssl FROM pg_stat_ssl WHERE pid=pg_backend_pid()),
      'ids', COALESCE(json_agg(event_id ORDER BY event_id), '[]'))
      FROM reaction_events WHERE session_id=:'sid' AND event->>'phase'='FINAL';"""
    for _ in range(30):
        output = subprocess.check_output(["psql", "-XAt", "-v", "ON_ERROR_STOP=1", "-v", f"sid={sid}"],
                                         input=sql, text=True)
        observed = json.loads(output)
        if observed["tls"] and observed["ids"] == expected:
            print(json.dumps({**result, "rds_tls": True, "rds_final_ids": expected}))
            return
        time.sleep(1)
    raise SystemExit("RDS FINALs did not match the WebSocket replay within 30 seconds")


if __name__ == "__main__":
    main()
