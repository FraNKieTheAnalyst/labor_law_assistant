"""Client LLM : Groq."""
import os
from groq import Groq
from src.config import GROQ_API_KEY, GROQ_MODEL, TEMPERATURE, MAX_TOKENS


class LLMClient:
    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY manquante. Créez un compte sur https://console.groq.com"
            )
        self.client = Groq(api_key=GROQ_API_KEY)
        self.model = GROQ_MODEL
    
    def generate(self, prompt: str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Tu es un assistant juridique spécialisé en droit du travail français. Réponds de manière précise et factuelle."},
                    {"role": "user", "content": prompt}
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"❌ Erreur LLM : {str(e)}"


_llm_client = None

def get_llm() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client