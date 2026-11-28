"""Trust the operating system's certificate store; verification stays on."""

import truststore


def use_system_certificates() -> None:
    # Needed where antivirus or a proxy re-signs HTTPS with a root only the OS knows.
    truststore.inject_into_ssl()
