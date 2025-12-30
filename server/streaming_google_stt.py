from livekit.agents import stt
from google.cloud import speech_v1p1beta1 as speech
import asyncio

class GoogleMultilingualSTT(stt.STT):
    def __init__(self, language_code="hi-IN", sample_rate_hz=16000):
        # ✅ pass capabilities properly to the parent class
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=True))
        
        self.language_code = language_code
        self.sample_rate_hz = sample_rate_hz
        self.client = speech.SpeechClient()

    # 👇 required abstract method (non-streaming)
    async def _recognize_impl(self, audio: bytes) -> stt.SpeechEvent:
        """Non-streaming fallback (required by base class)."""
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(text="")],
        )

    async def stream(self, *, conn_options=None):
        """Implements real-time streaming Google STT."""
        async def request_generator():
            async for frame in conn_options.input_stream:
                yield speech.StreamingRecognizeRequest(audio_content=frame.data)

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=self.sample_rate_hz,
            language_code=self.language_code,
            enable_automatic_punctuation=True,
            alternative_language_codes=[
                "en-IN", "hi-IN", "ta-IN", "mr-IN", "bn-IN", "gu-IN", "te-IN",
            ],
        )

        streaming_config = speech.StreamingRecognitionConfig(
            config=config, interim_results=True
        )

        # ⚠️ Google’s gRPC method is blocking — must be run in a thread
        loop = asyncio.get_event_loop()
        responses = await loop.run_in_executor(
            None,
            lambda: self.client.streaming_recognize(streaming_config, request_generator())
        )

        async for response in responses:
            for result in response.results:
                if not result.alternatives:
                    continue
                text = result.alternatives[0].transcript
                yield stt.SpeechEvent(
                    type=(
                        stt.SpeechEventType.FINAL_TRANSCRIPT
                        if result.is_final
                        else stt.SpeechEventType.PARTIAL_TRANSCRIPT
                    ),
                    alternatives=[stt.SpeechData(text=text)],
                )
