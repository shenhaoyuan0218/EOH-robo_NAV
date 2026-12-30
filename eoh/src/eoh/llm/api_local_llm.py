# Copyright (c) 2026 Fei Liu. MIT License.

import json
import logging
import urllib.request

logger = logging.getLogger("eoh")


class InterfaceLocalLLM:
    def __init__(self, url: str, timeout: int = 60):
        self._url = url
        self.timeout = timeout

    def get_response(self, content: str, max_retries: int = 5) -> str | None:
        payload = json.dumps(
            {
                "prompt": content.strip(),
                "repeat_prompt": 1,
                "params": {
                    "do_sample": True,
                    "add_special_tokens": False,
                    "skip_special_tokens": True,
                },
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    self._url, data=payload, headers=headers, method="POST"
                )
                with urllib.request.urlopen(
                    req, timeout=self.timeout
                ) as resp:
                    if resp.status == 200:
                        parsed = json.loads(resp.read().decode("utf-8"))
                        res_content = parsed.get("content")
                        if res_content:
                            return res_content[0]
            except Exception as exc:
                logger.debug(
                    "Local LLM error (%d/%d): %s",
                    attempt + 1,
                    max_retries,
                    exc,
                )
        return None
