# History fixtures

Gradio 6.33.1 shapes (installed under
`/mnt/scratch-artemis/giuseppe/venvs/melt-chat/lib/python3.12/site-packages/gradio/`):

- `chat_interface.py`, `ChatInterface._message_as_message_dict`: a multimodal
  `{"text", "files"}` message becomes ONE history entry
  `{"role": "user", "content": [{"path": f} for f in files] + [text if text]}` —
  files first, text last; empty text adds no text item. Assistant string replies
  become `{"role": "assistant", "content": <str>}`.
- `components/chatbot.py`, `Chatbot.postprocess` then `Chatbot.preprocess`:
  after a client round-trip each entry is normalized to
  `{"role", "metadata": null, "content": [...], "options": null}` where file
  items are `{"file": {"path", "url", "size", "orig_name", "mime_type",
  "is_stream", "meta": {"_type": "gradio.FileData"}}, "alt_text": null,
  "type": "file"}` and text items are `{"text": ..., "type": "text"}`.
  These fixtures use that normalized shape — the shape the next submit reads
  back from `chatbot_state` (`chat_interface.py`, `_setup_events`).

One line per fixture:

- `history_text_only.json` — text-only user + assistant entries, per
  `_message_as_message_dict` (multimodal branch) normalized by `Chatbot.preprocess`.
- `history_audio_only.json` — one file item, no text item (empty text is omitted
  by `_message_as_message_dict`), normalized by `Chatbot.preprocess`.
- `history_text_and_audio.json` — one file item then the text item, per
  `_message_as_message_dict`, normalized by `Chatbot.preprocess`.
- `history_two_clips.json` — two file items (in upload order) then text, per
  `_message_as_message_dict`, normalized by `Chatbot.preprocess`.
- `history_multi_turn.json` — text+audio user entry then a text assistant entry,
  i.e. `_append_message_to_history` output after one successful round-trip.

Path placeholders `__CLIP_A__` / `__CLIP_B__` are replaced by the tests with the
real generated wav paths from `tests/conftest.py` (`wav_16k_mono_1s` = clip A,
`wav_48k_stereo_2s` = clip B), whose lengths differ so clip order is checkable
at 16 kHz (16000 vs ~32000 samples).
