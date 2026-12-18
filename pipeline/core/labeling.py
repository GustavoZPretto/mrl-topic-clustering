from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import nltk
from nltk.corpus import stopwords
import numpy as np

# Download Portuguese stopwords if not already available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class TopicNamer:
    def __init__(self, num_palavras=5, language='portuguese'):
        self.num_palavras = num_palavras
        # NLTK stopwords of the corpus language (Portuguese by default)
        language_stopwords = set(stopwords.words(language))
        self.vectorizer = CountVectorizer(
            stop_words=list(language_stopwords),
            max_features=5000,
            min_df=1,
            max_df=0.8
        )
    
    def extrair_palavras_chave(self, textos: list, labels: list) -> dict:
        """
        Agrupa todos os textos de um mesmo cluster e extrai as palavras mais relevantes.
        """
        if len(textos) == 0 or len(labels) == 0:
            return {}

        df = pd.DataFrame({'texto': textos, 'label': labels})
        # Junta os textos do mesmo tópico em um 'super documento'
        docs_por_topico = df.groupby('label')['texto'].apply(' '.join).reset_index()
        
        # Ignora o cluster de ruído
        docs_por_topico = docs_por_topico[docs_por_topico.label != -1].reset_index(drop=True)

        if docs_por_topico.empty:
            return {}
        
        # Calcula a frequência das palavras
        matriz_contagem = self.vectorizer.fit_transform(docs_por_topico['texto'])
        palavras = self.vectorizer.get_feature_names_out()
        
        rotulos = {}
        for i, row in docs_por_topico.iterrows():
            topico_id = row['label']
            frequencias = matriz_contagem[i].toarray()[0]
            if not np.any(frequencias):
                primeiros_tokens = row['texto'].split()
                rotulos[topico_id] = primeiros_tokens[0] if primeiros_tokens else f'topico_{topico_id}'
                continue

            indices_top_n = frequencias.argsort()[-self.num_palavras:][::-1]
            
            top_palavras = [palavras[idx] for idx in indices_top_n]
            rotulos[topico_id] = " - ".join(top_palavras)
            
        return rotulos