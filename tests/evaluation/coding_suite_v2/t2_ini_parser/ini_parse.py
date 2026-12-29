def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse INI text into {section: {key: value}}.
    Ignore blank lines and lines starting with # or ;.
    Strip whitespace around section names, keys, and values.
    Strip inline comments starting with ; or # only when preceded by whitespace.
    Keys before any section go into 'DEFAULT'.
    """
    raise NotImplementedError
