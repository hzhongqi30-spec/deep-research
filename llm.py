import httpx
import json
from typing import Optional, AsyncIterator
from config import settings


class MiniMaxLLM:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.MINIMAX_API_KEY
        self.model = model or settings.MINIMAX_MODEL
        self.base_url = settings.MINIMAX_BASE_URL

    def _get_headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _ensure_configured(self):
        if not self.api_key or self.api_key == "minimax-your-key-here":
            raise ValueError(
                "MINIMAX_API_KEY 未配置，请在环境变量或 .env 中设置真实的 MiniMax API Key"
            )

    def _extract_text(self, data: dict) -> str:
        """从不同响应结构中提取文本，失败时抛出可诊断异常。"""
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                raise ValueError(f"LLM 返回的 choices[0] 类型异常: {type(first_choice)}")

            message = first_choice.get("message")
            if isinstance(message, dict):
                content = (
                    message.get("content")
                    or message.get("reasoning_content")
                    or ""
                )
                if content:
                    return str(content)

            text = first_choice.get("text")
            if text:
                return str(text)

        for key in ("reply", "output_text", "text", "content"):
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value

        raise ValueError(
            f"LLM 返回中未找到可用文本，keys={list(data.keys())[:10]}, "
            f"choices_type={type(choices).__name__}"
        )

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        system_prompt: Optional[str] = None,
    ) -> str:
        """同步生成调用"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 超长 prompt 截断（MiniMax M2.7 上下文 204,800 tokens，较宽松）
        MAX_PROMPT_CHARS = 15000  # 约 3750 tokens
        if len(prompt) > MAX_PROMPT_CHARS:
            print(f"  [截断] prompt {len(prompt)} → {MAX_PROMPT_CHARS} 字符")
            prompt = prompt[:MAX_PROMPT_CHARS]

        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        self._ensure_configured()

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/text/chatcompletion_v2",
                headers=self._get_headers(),
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            content = self._extract_text(data).strip()
            if not content:
                raise ValueError("LLM 返回文本为空")
            return content

    async def generate_streaming(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        system_prompt: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """流式生成调用"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        self._ensure_configured()

        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/text/chatcompletion_v2",
                headers=self._get_headers(),
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        if line.strip() == "data: [DONE]":
                            break
                        try:
                            chunk = json.loads(line[6:])
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue

    async def generate_with_retry(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        system_prompt: Optional[str] = None,
        max_retries: int = 3,
    ) -> str:
        """带重试的生成调用"""
        import tenacity

        @tenacity.retry(
            stop=tenacity.stop_after_attempt(max_retries),
            wait=tenacity.wait_exponential(multiplier=1, min=2, max=10),
            reraise=True,
        )
        async def _call():
            return await self.generate(prompt, temperature, max_tokens, system_prompt)

        return await _call()


llm = MiniMaxLLM()
