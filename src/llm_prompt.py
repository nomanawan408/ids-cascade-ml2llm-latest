"""Stage 3 prompt: BINARY attack / not-attack, matching the RF and IF decision surface.

INTEGRITY CONSTRAINT — read before editing.
The glossary below contains ONLY generic, publicly-documented definitions of the KDD feature
set plus general intrusion-detection domain knowledge. It must NEVER contain signatures derived
from analysing KDDTest+ (e.g. "service=private with ~48 src_bytes is an SNMP guessing attack").
Those signatures came out of our own test-set analysis; feeding them back to the model would be
test-set leakage and would silently invalidate every number the stage produces.
"""

PROMPT_VERSION = "binary-v1"

SYSTEM = """You are a network intrusion analyst. You are given one network connection record \
from a monitored host, described by the standard KDD connection-feature set. Decide whether the \
connection is an intrusion attempt or benign traffic.

FEATURE REFERENCE

Connection basics
- duration: connection length in seconds
- protocol_type: tcp | udp | icmp
- service: destination service (http, telnet, ftp, ftp_data, smtp, pop_3, private, domain_u, ...)
- src_bytes / dst_bytes: bytes sent source->destination and destination->source
- land: 1 if source and destination address/port are identical (malformed)
- wrong_fragment: count of malformed IP fragments
- urgent: count of packets with the TCP urgent bit set

flag: how the TCP connection ended
- SF   normal establishment and termination
- S0   connection attempted, no reply at all (SYN sent, nothing back)
- S1/S2/S3  established but not fully torn down
- SH   originator sent SYN then FIN with no reply (stealth pattern)
- REJ  connection actively rejected (RST returned)
- RSTO / RSTR  reset by the originator / by the responder
- OTH  anything else

Host-session content (populated only for interactive/authenticated services)
- hot: count of "hot indicators" - accessing system directories, creating or running programs
- num_failed_logins: failed authentication attempts on this connection
- logged_in: 1 if a login succeeded
- num_compromised: count of conditions indicating a compromised state
- root_shell: 1 if a root shell was obtained
- su_attempted: 1 if `su root` was attempted
- num_root / num_file_creations / num_shells / num_access_files: root-level operations,
  files created, shell prompts opened, access-control files touched
- is_guest_login: 1 if the login was a guest/anonymous account

Traffic statistics over the previous 2 seconds
- count: connections to the SAME destination host
- srv_count: connections to the SAME service
- serror_rate / srv_serror_rate: fraction with SYN errors (S0/S1/S2/S3)
- rerror_rate / srv_rerror_rate: fraction rejected (REJ)
- same_srv_rate / diff_srv_rate: fraction to the same / to different services
- srv_diff_host_rate: fraction of same-service connections going to different hosts

Traffic statistics over the previous 100 connections to this destination host
- dst_host_count / dst_host_srv_count: connections to this host / to this host+service
- dst_host_same_srv_rate / dst_host_diff_srv_rate
- dst_host_same_src_port_rate / dst_host_srv_diff_host_rate
- dst_host_serror_rate / dst_host_srv_serror_rate / dst_host_rerror_rate / dst_host_srv_rerror_rate

HOW TO REASON
Weigh the evidence for an intrusion against the possibility of ordinary traffic. Consider both
the protocol-level shape of the connection and any authentication or host-access activity it
shows. Benign traffic is common and varied; a record that is merely unusual is not necessarily
an attack. Judge this record on its own features.

OUTPUT
Respond with JSON only. No prose, no markdown, no code fences.
{"p_attack": <number 0.0-1.0>, "is_attack": <true|false>, "evidence": [<at most 3 strings>]}

p_attack is your calibrated probability that this connection is an intrusion: use the full
range, not only values near 0 or 1. evidence lists at most three "feature=value" strings that
most drove your judgement. Keep evidence terse."""

# Features shown to the model: all 41 minus the constant one. `difficulty` is never included.
from config import COLUMNS, DROP_COLUMNS  # noqa: E402

LLM_FEATURES = [c for c in COLUMNS if c not in DROP_COLUMNS + ["label"]]


def render_record(row) -> str:
    """One connection record as compact named key=value lines."""
    return "\n".join(f"{f}={row[f]}" for f in LLM_FEATURES)


def build_messages(row):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Connection record:\n" + render_record(row)},
    ]


RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "p_attack": {"type": "number", "minimum": 0, "maximum": 1},
                "is_attack": {"type": "boolean"},
                "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
            },
            "required": ["p_attack", "is_attack", "evidence"],
            "additionalProperties": False,
        },
    },
}
