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

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/text/chatcompletion_v2",
                headers=self._get_headers(),
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

            # 防御式解析：处理 choices 为空/None/结构异常
            choices = data.get("choices")
            if not choices or not isinstance(choices, list) or len(choices) == 0:
                print(f"  [LLM警告] choices 异常: {choices}，返回空字符串")
                return ""

            first_choice = choices[0]
            if not isinstance(first_choice, dict):
                print(f"  [LLM警告] choices[0] 类型异常: {type(first_choice)}，返回空字符串")
                return ""

            message = first_choice.get("message")
            if not isinstance(message, dict):
                print(f"  [LLM警告] message 字段异常: {message}，返回空字符串")
                return ""

            # MiniMax M2.7 会把内容放在 reasoning_content 字段（推理模式）
            content = message.get("content", "") or message.get("reasoning_content", "")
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
