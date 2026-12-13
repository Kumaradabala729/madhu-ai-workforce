
"""Provider-independent interfaces for MADHU voice processing."""

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.tts_base import (
    BaseTTSProvider,
)

from app.services.voice_providers.factory import (
    create_stt_provider,
    create_tts_provider,
)


__all__ = [
    "BaseSTTProvider",
    "BaseTTSProvider",
    "create_stt_provider",
    "create_tts_provider",
]
