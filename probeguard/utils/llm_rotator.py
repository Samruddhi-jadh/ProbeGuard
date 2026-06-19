import os
import time
import groq
import openai  # OpenRouter uses OpenAI-compatible API

class MultiProviderClient:
    def __init__(self, api_keys=None, model=None):
        self.api_keys = api_keys
        self.default_model = model
        self.providers = self._init_providers()
        self.current_index = 0
        self.chat = self
        self.completions = self

    def _init_providers(self):
        providers = []

        # 1. Groq
        groq_key = os.getenv("GROQ_API_KEY") or (self.api_keys[0] if self.api_keys else None)
        if groq_key:
            providers.append({
                "name": "Groq",
                "client": groq.Groq(api_key=groq_key),
                "model": "llama-3.3-70b-versatile",
                "type": "groq"
            })

        # 2. Google Gemini via OpenAI-compatible endpoint (1M tokens/day)
        gemini_key = os.getenv("GEMINI_API_KEY")
        if gemini_key:
            providers.append({
                "name": "Gemini",
                "client": openai.OpenAI(
                    api_key=gemini_key,
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
                ),
                "model": "gemini-2.0-flash",
                "type": "openai_compat"
            })

        # 3. OpenRouter ($1 free credit, many models)
        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        if openrouter_key:
            providers.append({
                "name": "OpenRouter",
                "client": openai.OpenAI(
                    api_key=openrouter_key,
                    base_url="https://openrouter.ai/api/v1"
                ),
                "model": "meta-llama/llama-3.3-70b-instruct:free",
                "type": "openai_compat"
            })

        if not providers:
            raise ValueError("No API keys found! Set at least one in your .env file.")

        print(f"[Rotator] Loaded {len(providers)} provider(s): {[p['name'] for p in providers]}")
        return providers

    def _next_provider(self):
        self.current_index = (self.current_index + 1) % len(self.providers)
        p = self.providers[self.current_index]
        print(f"[Rotator] Switched to → {p['name']}")

    def create(self, **kwargs):
        attempts = 0
        total = len(self.providers)

        while attempts < total:
            provider = self.providers[self.current_index]
            kwargs["model"] = provider["model"]  # use provider's model

            try:
                print(f"[Rotator] Using {provider['name']}...")
                response = provider["client"].chat.completions.create(**kwargs)
                return response

            except Exception as e:
                err = str(e).lower()
                if "rate limit" in err or "429" in err or "quota" in err:
                    print(f"[Rotator] {provider['name']} rate limited. Switching...")
                    self._next_provider()
                    time.sleep(2)
                    attempts += 1
                else:
                    raise e  # non-rate-limit error, don't swallow it

        raise Exception("[Rotator] All providers rate limited. Wait and retry later.")