"""Qwen Audio Realtime backend (Alibaba Model Studio).

Speaks DashScope's WebSocket protocol for the audio-only Qwen Audio Realtime
models (`qwen-audio-3.1-realtime-plus` and `qwen-audio-3.1-realtime-flash`).
See `src/freefall/live/qwen.py` for the separate Qwen Omni realtime backend.

The family has no image input, so screen frames are dropped and the session
runs in audio mode. Input audio is 16 kHz PCM16; output audio is 24 kHz
PCM16. Function tools use the nested DashScope schema (unlike OpenAI
Realtime's flat tool entries).
"""

from __future__ import annotations

import base64
import json
import ssl
from typing import Any, AsyncIterator, Sequence
from urllib.parse import urlencode

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..types import Frame, ToolSpec
from .base import LiveEvent, Usage, resample_pcm16
from .openai import OpenAIRealtimeBackend

DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/api-ws/v1"
DEFAULT_MODEL = "qwen-audio-3.1-realtime-flash"
DEFAULT_VOICE_31 = "longanqian_v3.1"
DEFAULT_VOICE_30 = "longanqian"


def usage_from(u: dict[str, Any]) -> Usage:
    i = u.get("input_tokens_details") or u.get("input_token_details") or {}
    o = u.get("output_tokens_details") or u.get("output_token_details") or {}
    out = Usage(
        in_text=int(i.get("text_tokens") or 0),
        in_audio=int(i.get("audio_tokens") or 0),
        out_text=int(o.get("text_tokens") or 0),
        out_audio=int(o.get("audio_tokens") or 0),
    )
    if not i and u.get("input_tokens"):
        out.in_text = int(u["input_tokens"])
    if not o and u.get("output_tokens"):
        out.out_text = int(u["output_tokens"])
    return out


class QwenAudioRealtimeBackend(OpenAIRealtimeBackend):
    """Audio-only realtime backend for qwen-audio-3.x-realtime-* models."""

    max_fps = 0.0
    audio_rate = 16_000
    prefers_crops = False
    sees_screen = False
    vendor = "qwen-audio"
    function_call_event = "response.function_call_arguments.done"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        silence_ms: int = 300,
        speak: bool = False,
        voice: str | None = None,
        language: str | None = None,
        realtime_planning: bool = True,
    ):
        self.realtime_planning = realtime_planning
        super().__init__(
            model,
            api_key=api_key,
            base_url=base_url,
            silence_ms=silence_ms,
            speak=speak,
            transcribe=None,
        )
        self.voice = voice or (DEFAULT_VOICE_30 if "3.0" in model else DEFAULT_VOICE_31)
        self.language = language or None
        self._last_input_text = ""
        self._seen_calls: set[str] = set()

    def url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/realtime"):
            base = base[: -len("/realtime")]
        return base.replace("https://", "wss://", 1) + "/realtime?" + urlencode({"model": self.model})

    def turn_detection(self) -> dict[str, Any]:
        silence = min(6000, max(200, int(self.silence_ms or 800)))
        return {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": silence}

    def session_update(self, system: str, tools: Sequence[ToolSpec]) -> dict:
        session: dict[str, Any] = {
            "modalities": ["text", "audio"] if self.speak else ["text"],
            "voice": self.voice,
            "instructions": system,
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "turn_detection": self.turn_detection(),
            "max_history_turns": 50,
        }
        if self.language:
            session["input_audio_transcription"] = {"language": self.language}
        if tools:
            session["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]
        return {"type": "session.update", "session": session}

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        url = self.url()
        self._cm = connect(
            url,
            ssl=ssl.create_default_context(cafile=certifi.where()),
            additional_headers={
                "Authorization": f"Bearer {self._key}",
                "x-dashscope-dataInspection": "disable",
            },
            max_size=16 << 20,
            proxy=ws_proxy(url),
        )
        self._ws = await self._cm.__aenter__()
        self._last_input_text = ""
        self._seen_calls.clear()
        await self._send(self.session_update(system, tools))

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        await self._send(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(resample_pcm16(pcm, rate, 16_000)).decode(),
            }
        )

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        return False

    def _emit_tool_call(self, call_id: str, name: str, arguments: Any) -> LiveEvent | None:
        if not name:
            return None
        if call_id:
            if call_id in self._seen_calls:
                return None
            self._seen_calls.add(call_id)
        try:
            args = json.loads(arguments or "{}")
        except (TypeError, ValueError):
            args = {"_raw": arguments}
        if not isinstance(args, dict):
            args = {"_raw": args}
        return LiveEvent("tool_call", call_id=call_id, name=name, args=args)

    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            try:
                raw = await self._ws.recv()
            except ConnectionClosed as exc:
                yield LiveEvent("error", text=f"closed ({exc.code})")
                yield LiveEvent("closed")
                return
            try:
                ev = json.loads(raw)
            except (TypeError, ValueError):
                continue
            kind = ev.get("type", "")
            if kind == "error":
                err = ev.get("error") or {}
                message = str(err.get("message") or ev.get("message") or "error")
                code = err.get("code")
                text = f"{code}: {message}" if code and str(code) != message else message
                yield LiveEvent("error", text=text)
            elif kind == "response.audio_transcript.delta" or (
                not self.speak and kind in ("response.text.delta", "response.output_text.delta")
            ):
                delta = ev.get("delta") or ""
                if delta:
                    yield LiveEvent("transcript_out", text=delta)
            elif kind in ("response.audio.delta", "response.output_audio.delta"):
                delta = ev.get("delta") or ""
                if delta:
                    try:
                        audio = base64.b64decode(delta)
                    except (ValueError, TypeError):
                        audio = b""
                    if audio:
                        yield LiveEvent("audio_out", audio=audio)
            elif kind == "conversation.item.input_audio_transcription.delta":
                confirmed = str(ev.get("text") or "")
                previous = self._last_input_text
                if confirmed.startswith(previous):
                    delta = confirmed[len(previous) :]
                else:
                    delta = confirmed
                self._last_input_text = confirmed
                if delta:
                    yield LiveEvent("transcript_in", text=delta)
            elif kind == "conversation.item.input_audio_transcription.completed":
                transcript = str(ev.get("transcript") or "")
                self._last_input_text = ""
                yield LiveEvent("transcript_in", text=transcript, final=True)
            elif kind == "conversation.item.input_audio_transcription.failed":
                self._last_input_text = ""
                err = ev.get("error") or {}
                yield LiveEvent("error", text=str(err.get("message") or err.get("code") or "transcription failed"))
            elif kind == "input_audio_buffer.speech_started":
                self._last_input_text = ""
                yield LiveEvent("activity", active=True)
            elif kind == "input_audio_buffer.speech_stopped":
                yield LiveEvent("activity", active=False)
            elif kind == "response.function_call_arguments.done":
                event = self._emit_tool_call(
                    str(ev.get("call_id") or ""),
                    str(ev.get("name") or ""),
                    ev.get("arguments"),
                )
                if event is not None:
                    yield event
            elif kind == "response.output_item.done":
                item = ev.get("item") or {}
                if item.get("type") == "function_call" and item.get("status") in (None, "completed"):
                    event = self._emit_tool_call(
                        str(item.get("call_id") or ev.get("call_id") or ""),
                        str(item.get("name") or ""),
                        item.get("arguments"),
                    )
                    if event is not None:
                        yield event
            elif kind == "response.done":
                resp = ev.get("response") or {}
                status = resp.get("status")
                if status == "cancelled":
                    yield LiveEvent("interrupted")
                elif status == "failed":
                    details = resp.get("status_details") or {}
                    reason = details.get("reason") if isinstance(details, dict) else ""
                    yield LiveEvent("error", text=f"response failed: {reason or status}")
                if resp.get("usage"):
                    try:
                        yield LiveEvent("usage", usage=usage_from(resp["usage"]))
                    except Exception:
                        pass
                self._last_input_text = ""
                yield LiveEvent("turn_complete")

    async def close(self) -> None:
        await super().close()


def create(model: str, config, **kw) -> QwenAudioRealtimeBackend:
    language = str(getattr(config, "stt_language", "") or "").strip().lower().split("-")[0] or None
    return QwenAudioRealtimeBackend(
        model or DEFAULT_MODEL,
        api_key=config.api_key("dashscope"),
        base_url=config.base_url("dashscope") or DEFAULT_BASE_URL,
        language=language,
        realtime_planning=config.qwen_audio_realtime_planning,
        **kw,
    )
