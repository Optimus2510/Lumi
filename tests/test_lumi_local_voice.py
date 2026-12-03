"""Regression coverage for local-only voice routing, with mocked model weights."""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np
import soundfile as sf
from openjarvis import ultron_voice
from openjarvis.speech import _tts_discovery, _discovery
from openjarvis.server import jarvis_brain
from openjarvis.tools.text_to_speech import TextToSpeechTool


class LocalVoiceTests(unittest.TestCase):
    def test_local_wav_and_legacy_voice(self):
        buffer = io.BytesIO()
        sf.write(buffer, np.ones(2400, dtype=np.float32) * 0.1, 24000, format='WAV')
        backend = Mock()
        backend.available_voices.return_value = ['bm_george']
        backend.synthesize.return_value = SimpleNamespace(audio=buffer.getvalue())
        with patch.object(ultron_voice, 'local_backend', return_value=backend):
            audio, rate = ultron_voice.synth('Hello', 'en-US-ChristopherNeural', speed=1.05)
        backend.synthesize.assert_called_once_with('Hello', voice_id='bm_george', speed=1.05, output_format='wav')
        self.assertEqual(rate, 24000)
        self.assertEqual(len(audio), 2400)

    def test_empty_audio_fails(self):
        backend = Mock()
        backend.available_voices.return_value = ['bm_george']
        backend.synthesize.return_value = SimpleNamespace(audio=b'')
        with patch.object(ultron_voice, 'local_backend', return_value=backend):
            with self.assertRaises(RuntimeError):
                ultron_voice.synth('Hello')

    def test_cpu_backend_reused(self):
        with patch.object(ultron_voice, '_BACKEND', None), patch('openjarvis.speech.kokoro_tts.KokoroTTSBackend') as cls:
            self.assertIs(ultron_voice.local_backend(), ultron_voice.local_backend())
            cls.assert_called_once_with(device='cpu')

    def test_cloud_tts_preference_never_used(self):
        backend = Mock()
        backend.health.return_value = True
        with patch.object(ultron_voice, 'local_backend', return_value=backend):
            self.assertIs(_tts_discovery.get_tts_backend('openai_tts'), backend)
            backend.health.return_value = False
            self.assertIsNone(_tts_discovery.get_tts_backend('elevenlabs'))

    def test_cloud_stt_preference_never_used(self):
        cfg = SimpleNamespace(speech=SimpleNamespace(backend='deepgram'))
        with patch.object(_discovery, '_create_backend', return_value=None) as create:
            self.assertIsNone(_discovery.get_speech_backend(cfg))
            create.assert_called_once_with('faster-whisper', cfg)

    def test_cloud_tts_tool_rejected(self):
        result = TextToSpeechTool().execute(text='Hello', backend='cartesia', voice_id='unused')
        self.assertFalse(result.success)
        self.assertIn('disabled', result.content)

    def test_hud_uses_local_voice_and_guard(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        app = FastAPI()
        app.include_router(jarvis_brain.jarvis_router)
        client = TestClient(app, base_url='http://127.0.0.1:8000')
        with patch.object(ultron_voice, 'synth', return_value=(np.zeros(2400), 24000)) as synth:
            response = client.post('/v1/jarvis/speak', json={'text':'Hello','voice_id':'bm_george','speed':1.05}, headers={'Origin':'http://127.0.0.1:8000'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content[:4], b'RIFF')
            synth.assert_called_once_with('Hello', 'bm_george', speed=1.05)
            response = client.post('/v1/jarvis/speak', json={'text':'Hello'}, headers={'Origin':'https://foreign.example'})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(synth.call_count, 1)

if __name__ == '__main__':
    unittest.main()
