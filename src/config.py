"""Shared constants for the NSL-KDD three-stage cascade.

Official split discipline: KDDTrain+ is the ONLY source of training and validation data.
KDDTest+ is held out untouched and evaluated exactly once, at the end.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

RANDOM_STATE = 42
VAL_FRACTION = 0.20

# NSL-KDD ships headerless: 41 features + label + difficulty = 43 columns.
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# difficulty       -> LEAKAGE: encodes how many of 21 reference classifiers got the record right.
# num_outbound_cmds -> constant zero in both splits.
DROP_COLUMNS = ["difficulty", "num_outbound_cmds"]

# Attack type -> family. The httptunnel->U2R and snmpgetattack->R2L assignments are the only
# ones that reproduce the canonical KDDTest+ family counts (7458/2421/2754/200); verified in
# preprocess.py by assertion, not taken on faith.
ATTACK_FAMILY = {
    "normal": "normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L", "phf": "R2L", "multihop": "R2L",
    "warezmaster": "R2L", "warezclient": "R2L", "spy": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R", "perl": "U2R",
    "httptunnel": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}

FAMILIES = ["normal", "DoS", "Probe", "R2L", "U2R"]

# Expected record counts — asserted at load time so a corrupt/rehosted file fails loudly.
EXPECTED_ROWS = {"KDDTrain+": 125973, "KDDTest+": 22544, "KDDTest-21": 11850}
EXPECTED_TEST_FAMILY = {"normal": 9711, "DoS": 7458, "Probe": 2421, "R2L": 2754, "U2R": 200}

# False-alarm budgets (fraction of VALIDATION NORMAL records the Isolation Forest may flag).
# tau_a is derived from these, never from sklearn's `contamination`.
FALSE_ALARM_BUDGETS = [0.01, 0.05, 0.10, 0.20]
