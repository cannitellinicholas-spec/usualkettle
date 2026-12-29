"""Reference for the limited INI dialect defined in this fixture."""
import re


def parse_ini(text):
    data = {}
    section = "DEFAULT"
    for line in text.splitlines():
        entry = re.split(r"\s+[;#]", line, maxsplit=1)[0].strip()
        if not entry or entry.startswith(("#", ";")):
            continue
        if entry.startswith("[") and entry.endswith("]"):
            section = entry[1:-1].strip()
            data.setdefault(section, {})
        else:
            key, value = entry.split("=", 1)
            data.setdefault(section, {})[key.strip()] = value.strip()
    return data
