"""Moteur RAG avec recherche vectorielle ChromaDB."""
import re
from typing import List, Dict, Tuple

from src.embedder import Embedder


class RAGEngine:
    """Moteur de recherche sur la base vectorielle."""
    
    def __init__(self):
        self.embedder = Embedder()
    
    def recherche(self, question: str, max_results: int = 5) -> Tuple[List[Dict], str, float]:
        """Recherche intelligente."""
        match = re.search(r'[LDRT]\d{4}(?:-\d+)?', question.upper())
        
        if match:
            numero = match.group()
            chunks = self.embedder.search_by_article_number(numero)
            type_recherche = f"numéro ({numero})"
            
            if not chunks:
                chunks = self.embedder.search(question, max_results)
                type_recherche = f"numéro ({numero}, fallback vectoriel)"
        else:
            chunks = self.embedder.search(question, max_results)
            type_recherche = "vectorielle"
        
        score_confiance = 0.0
        if chunks:
            distances = [c["distance"] for c in chunks]
            min_dist = min(distances)
            score_confiance = max(0, min(1, 1 - min_dist / 1.5))
        
        return chunks, type_recherche, score_confiance
    
    def formater_contexte(self, chunks: List[Dict]) -> str:
        """Formate les chunks pour le prompt LLM."""
        blocs = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk["metadata"]
            bloc = f"""[Document {i}]
Article {meta.get('numero', 'N/A')} - {meta.get('titre', 'N/A')}
Hiérarchie: {meta.get('contexte_hierarchie', 'N/A')}
État: {meta.get('etat', 'N/A')}

{meta.get('texte', 'N/A')}
"""
            blocs.append(bloc)
        return "\n\n".join(blocs)
    
    def construire_prompt(self, question: str, chunks: List[Dict]) -> str:
        """Construit le prompt complet pour le LLM."""
        contexte = self.formater_contexte(chunks)
        
        numeros = [c["metadata"].get("numero", "") for c in chunks]
        numeros_str = ", ".join([n for n in numeros if n])
        
        return f"""Tu es un expert en droit du travail français. Réponds à la question UNIQUEMENT sur la base des articles du Code du travail fournis ci-dessous.

CONTEXTE (Articles du Code du travail) :
{contexte}

QUESTION : {question}

RÈGLES ABSOLUES :
1. Cite les articles par leur NUMÉRO EXACT (ex: "Selon l'article L1231-1...") — JAMAIS "Document 1" ou "le texte ci-dessus"
2. Tu ne peux citer QUE ces articles : {numeros_str}
3. Si le contexte ne permet pas de répondre, dis : "Je ne trouve pas cette information dans ma base de données du Code du travail."
4. N'invente AUCUNE information, AUCUN numéro d'article
5. Ne mentionne PAS "Document X" — utilise TOUJOURS le vrai numéro d'article

RÉPONSE :"""