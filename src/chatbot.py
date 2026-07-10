"""Logique conversationnelle du chatbot juridique."""
from src.rag_engine import RAGEngine
from src.llm_client import get_llm
from src.config import DISCLAIMER


class Chatbot:
    """Assistant juridique Code du travail."""
    
    def __init__(self):
        self.rag = RAGEngine()
        self.llm = get_llm()
    
    def _nettoyer_reponse_llm(self, texte: str) -> str:
        """Supprime TOUTE trace de disclaimer déjà présente dans la réponse LLM."""
        # Variantes possibles du disclaimer
        variantes = [
            "Cet assistant ne fournit pas de conseil juridique. Consultez un avocat ou l'inspection du travail pour votre situation personnelle.",
            "Cet assistant ne fournit pas de conseil juridique.",
            "Consultez un avocat ou l'inspection du travail pour votre situation personnelle.",
            "⚠️ Attention : la pertinence des documents trouvés est faible.",
            "⚠️ Attention :",
            "⚠️ **Avertissement** :",
            "⚠️ Avertissement :",
        ]
        
        for var in variantes:
            texte = texte.replace(var, "")
        
        # Nettoie les lignes vides multiples
        lignes = [l.strip() for l in texte.split('\n') if l.strip()]
        return '\n\n'.join(lignes)
    
    def ask(self, question: str) -> dict:
        """Pose une question et retourne la réponse structurée."""
        chunks, type_recherche, score_confiance = self.rag.recherche(question)
        
        avertissement_confiance = ""
        if score_confiance < 0.3:
            avertissement_confiance = (
                "\n\n⚠️ Attention : la pertinence des documents trouvés est faible. "
                "La réponse peut être imprécise."
            )
        
        if not chunks:
            return {
                "question": question,
                "reponse": (
                    "Je ne trouve pas cette information dans ma base de données du Code du travail."
                    + avertissement_confiance
                    + DISCLAIMER
                ),
                "chunks": [],
                "type_recherche": type_recherche,
                "score_confiance": score_confiance,
                "prompt": None
            }
        
        prompt = self.rag.construire_prompt(question, chunks)
        reponse_llm = self.llm.generate(prompt)
        
        # Nettoyage + ajout disclaimer unique
        reponse_nettoyee = self._nettoyer_reponse_llm(reponse_llm)
        reponse_finale = reponse_nettoyee + avertissement_confiance + DISCLAIMER
        
        return {
            "question": question,
            "reponse": reponse_finale,
            "chunks": [
                {
                    "numero": c["metadata"].get("numero"),
                    "titre": c["metadata"].get("titre"),
                    "distance": c.get("distance"),
                    "etat": c["metadata"].get("etat")
                }
                for c in chunks
            ],
            "type_recherche": type_recherche,
            "score_confiance": score_confiance,
            "prompt": prompt
        }


_chatbot = None

def get_chatbot() -> Chatbot:
    global _chatbot
    if _chatbot is None:
        _chatbot = Chatbot()
    return _chatbot