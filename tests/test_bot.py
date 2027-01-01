from __future__ import annotations

import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from bot.bale import BaleClient, BaleError
from bot.images import prepare_image
from bot.main import BaleBot, _image_reference, main
from bot.model import ModelClient, ModelError
from bot.state import StateStore, StateError


class FakeBale:
    def __init__(self, updates=None, image_bytes=b"not-a-real-image"):
        self.updates = list(updates or [])
        self.image_bytes = image_bytes
        self.sent = []
        self.poll_calls = []
        self.polling_ensured = False

    def ensure_polling(self):
        self.polling_ensured = True

    def get_me(self):
        return {"username": "fake_bale_bot"}

    def get_updates(self, *, offset=None, timeout=30, limit=100):
        self.poll_calls.append((offset, timeout))
        # Model Telegram's offset behavior: older updates are confirmed and
        # only updates at or above the requested offset are returned.
        self.updates = [
            update
            for update in self.updates
            if offset is None or update["update_id"] >= offset
        ]
        return list(self.updates)[:limit]

    def get_file(self, file_id):
        return {"file_id": file_id, "file_path": "photos/test.jpg"}

    def download_file(self, file_path):
        return self.image_bytes

    def send_message(self, chat_id, text, *, reply_to_message_id=None):
        self.sent.append(
            {
                "chat_id": chat_id,
                "text": text,
                "reply_to_message_id": reply_to_message_id,
            }
        )
        return {"message_id": 99}


class FakeModel:
    def __init__(self, answer="پاسخ آزمایشی", error=None):
        self.answer = answer
        self.error = error
        self.calls = []

    def chat(self, messages, *, max_tokens=512):
        self.calls.append({"messages": messages, "max_tokens": max_tokens})
        if self.error:
            raise self.error
        return self.answer


def text_update(update_id=1, text="سلام"):
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id + 10,
            "from": {"id": 20, "is_bot": False},
            "chat": {"id": 30},
            "text": text,
        },
    }


def image_update(update_id=1):
    update = text_update(update_id, text="")
    update["message"].pop("text")
    update["message"]["caption"] = "این عکس چیست؟"
    update["message"]["photo"] = [
        {"file_id": "small", "width": 100, "height": 100, "file_size": 100},
        {"file_id": "large", "width": 1000, "height": 800, "file_size": 500},
    ]
    return update


class BotTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.state = StateStore(str(Path(self.tempdir.name) / "state.json"))

    def tearDown(self):
        self.tempdir.cleanup()

    def make_bot(self, bale, model, **kwargs):
        return BaleBot(bale, model, self.state, once=True, **kwargs)

    def test_text_message_is_answered_and_offset_is_saved(self):
        bale = FakeBale([text_update()])
        model = FakeModel()
        bot = self.make_bot(bale, model)

        bot.run()

        self.assertTrue(bale.polling_ensured)
        self.assertEqual(bot.offset, 2)
        self.assertEqual(self.state.offset, 2)
        self.assertEqual(bale.sent[0]["text"], "پاسخ آزمایشی")
        self.assertEqual(bale.sent[0]["reply_to_message_id"], 11)
        self.assertEqual(model.calls[0]["messages"][1]["role"], "user")

    def test_image_uses_largest_photo_and_multimodal_content(self):
        bale = FakeBale([image_update()])
        model = FakeModel()
        bot = self.make_bot(bale, model)

        with patch("bot.main.prepare_image", return_value="data:image/jpeg;base64,AA==") as prepare:
            bot.run()

        prepare.assert_called_once()
        content = model.calls[0]["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(content[0]["image_url"]["url"], "data:image/jpeg;base64,AA==")
        self.assertIn("این عکس چیست؟", content[1]["text"])
        self.assertEqual(bale.sent[0]["text"], "پاسخ آزمایشی")

    def test_once_drains_multiple_batches(self):
        bale = FakeBale([text_update(1, "یک"), text_update(2, "دو")])
        model = FakeModel()
        bot = self.make_bot(bale, model)

        bot.run()

        self.assertEqual(len(bale.sent), 2)
        self.assertEqual(bot.offset, 3)
        self.assertEqual(self.state.offset, 3)

    def test_model_failure_does_not_acknowledge_update(self):
        bale = FakeBale([text_update()])
        model = FakeModel(error=ModelError("test failure"))
        bot = self.make_bot(bale, model)

        with self.assertRaises(ModelError):
            bot.run()

        self.assertIsNone(bot.offset)
        self.assertIsNone(self.state.offset)
        self.assertEqual(bale.sent, [])

    def test_bot_own_message_is_ignored(self):
        update = text_update()
        update["message"]["from"]["is_bot"] = True
        bale = FakeBale([update])
        model = FakeModel()
        bot = self.make_bot(bale, model)

        bot.run()

        self.assertEqual(bale.sent, [])
        self.assertEqual(model.calls, [])
        self.assertEqual(bot.offset, 2)

    def test_image_reference_falls_back_to_image_document(self):
        message = {
            "document": {
                "file_id": "doc",
                "mime_type": "image/png",
                "file_name": "scan.png",
            }
        }
        self.assertEqual(_image_reference(message)["file_id"], "doc")

    def test_confirmation_leaves_newer_updates_for_next_run(self):
        bale = FakeBale([text_update(1), text_update(2)])
        self.state.save_offset(2)  # update 1 was processed by an earlier run
        model = FakeModel()
        bot = BaleBot(bale, model, self.state, once=False, run_seconds=0)

        bot.run()

        self.assertEqual(bot.offset, 2)
        self.assertEqual(bale.sent, [])
        # The confirmation response returned update 2 but did not acknowledge
        # it.  A subsequent one-shot run can still process it.
        next_bot = BaleBot(bale, model, self.state, once=True)
        next_bot.run()
        self.assertEqual(len(bale.sent), 1)
        self.assertEqual(next_bot.offset, 3)

    def test_deadline_stops_batch_before_acknowledging_remaining_updates(self):
        bale = FakeBale()
        model = FakeModel()
        bot = self.make_bot(bale, model)
        updates = [text_update(1), text_update(2)]

        with patch("bot.main.time.monotonic", side_effect=[50, 101]):
            bot._process_batch(updates, deadline=100)

        self.assertEqual(bot.offset, 2)
        self.assertEqual(len(bale.sent), 1)
        self.assertEqual(self.state.offset, 2)


class MainTests(unittest.TestCase):
    def test_missing_token_fails_before_starting_model(self):
        with patch.dict("os.environ", {}, clear=True), patch("bot.main._model_context") as context:
            with self.assertLogs("melli", level="ERROR"):
                self.assertEqual(main(["--once"]), 1)
            context.assert_not_called()


class StateTests(unittest.TestCase):
    def test_state_round_trip_and_invalid_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "state.json"
            state = StateStore(str(path))
            state.touch()
            state.save_offset(42)
            loaded = StateStore(str(path))
            self.assertEqual(loaded.offset, 42)
            self.assertIsNotNone(loaded.data["last_run"])

            path.write_text('{"offset": -1}', encoding="utf-8")
            with self.assertRaises(StateError):
                StateStore(str(path))


class ImageTests(unittest.TestCase):
    def test_prepare_image_returns_resized_jpeg_data_url(self):
        from PIL import Image

        source = BytesIO()
        Image.new("RGB", (64, 32), "red").save(source, format="PNG")
        data_url = prepare_image(source.getvalue(), max_dimension=16)

        self.assertTrue(data_url.startswith("data:image/jpeg;base64,"))
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(BytesIO(raw)) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertLessEqual(max(image.size), 16)


class HttpResponse:
    def __init__(self, payload, status=200):
        self.payload = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self, *args):
        return self.payload


class ClientTests(unittest.TestCase):
    def test_bale_get_updates_uses_offset_and_long_poll_timeout(self):
        client = BaleClient("123:secret")
        response = HttpResponse({"ok": True, "result": [{"update_id": 4}]})
        with patch("bot.bale.urlopen", return_value=response) as urlopen:
            result = client.get_updates(offset=4, timeout=2)

        self.assertEqual(result, [{"update_id": 4}])
        request = urlopen.call_args.args[0]
        self.assertEqual(json.loads(request.data)["offset"], 4)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 35)

    def test_bale_error_does_not_contain_token(self):
        from urllib.error import HTTPError

        client = BaleClient("123:secret")
        error = HTTPError(
            "https://tapi.bale.ai/bot123:secret/getMe",
            400,
            "bad request",
            None,
            BytesIO(b'{"ok":false,"error_code":400,"description":"bad token"}'),
        )
        with patch("bot.bale.urlopen", side_effect=error):
            with self.assertRaises(BaleError) as caught:
                client.get_me()
        self.assertNotIn("secret", str(caught.exception))
        self.assertIn("bad token", str(caught.exception))

    def test_model_client_extracts_message_content(self):
        client = ModelClient("http://127.0.0.1:8080")
        response = HttpResponse(
            {"choices": [{"message": {"content": "  پاسخ مدل  "}}]}
        )
        with patch("bot.model.urlopen", return_value=response):
            self.assertEqual(client.chat([{"role": "user", "content": "سلام"}]), "پاسخ مدل")


if __name__ == "__main__":
    unittest.main()
