# embedding_llm_ptbr_eval
Avaliação de embeddings e LLMs em português. Trabalho realizado para a disciplina de “Aprendizado Profundo” do “Programa de Pós-Graduação em Ciência da Computação (PPGCC) da Unesp” https://www.ibilce.unesp.br/#!/pos-graduacao/programas-de-pos-graduacao/ciencia-da-computacao, ministrada pelo “Prof. Dr. Denis Henrique Pinheiro Salvadeo”.

## Avaliação de Embeddings e LLMs em Português

Este repositório implementa uma ferramenta para avaliar modelos de representação textual (embeddings) e modelos de linguagem (LLMs) aplicados a textos em português.
O objetivo central é oferecer uma infraestrutura local, clara e extensível para experimentação com diferentes modelos e datasets.

### Instalação

Antes de executar os experimentos, instale as dependências do projeto.  
Recomenda-se utilizar um ambiente virtual (venv, conda ou similar).

```bash
# Criar ambiente virtual (opcional, mas recomendado)
python3 -m venv env
source env/bin/activate   # Linux/macOS
env\Scripts\activate      # Windows

# Instalar dependências
pip install -r requirements.txt
```

### Objetivos

- Avaliar e mensurar a qualidade de embeddings aplicados a textos em português, utilizando tarefas de similaridade semântica e busca por similaridade.

- Avaliar o desempenho de LLMs em tarefas de Perguntas e Respostas (QA).

- Fornecer uma ferramenta local, modular e adaptável, útil como base para novos experimentos com embeddings, LLMs e datasets adicionais.

- Comparar modelos de forma objetiva, utilizando métricas clássicas e amplamente aceitas.

## Tarefas Avaliadas

### Similaridade Semântica (Similarity Search)
Tarefa utilizada para avaliar modelos de embeddings.  
Verifica o quão bem os vetores representam textos em português a partir do ranking gerado para pares *(consulta → documentos)*.

**Métricas:**
- NDCG@k
- MAP@k
- Recall@k
- Precision@k

### Perguntas e Respostas (Question Answering – QA)
Tarefa utilizada para avaliar LLMs, comparando a resposta gerada com uma resposta de referência.

**Métricas:**
- BLEU
- ROUGE


## Datasets Utilizados

### JurisTCU

Dataset brasileiro para Recuperação de Informação no domínio jurídico, contendo consultas, documentos e julgamentos de relevância (qrels).  
Adequado para avaliação de embeddings em tarefas de ranking e Similarity Search.

**HuggingFace:**  
https://huggingface.co/datasets/LeandroRibeiro/JurisTCU

**Artigo:**  
FERNANDES, Leandro C.; RIBEIRO, Leandro S.; CASTRO, Marcos V. B.; PACHECO, Leonardo A. S.; SANDES, Edans F. O.  
*JurisTCU: A Brazilian Portuguese Information Retrieval Dataset with Query Relevance Judgments.*  
arXiv:2503.08379, 2025.  
https://arxiv.org/abs/2503.08379

**Uso no projeto:**  
Avaliação da qualidade de embeddings por meio de Similarity Search (NDCG, MAP, Recall, Precision).

---

### Quati

Benchmark em português para Recuperação de Informação e Question Answering, contendo corpus, consultas e qrels.  
Construído por falantes nativos, é atualmente um dos principais recursos abertos para avaliação de embeddings em português.

**Repositório:**  
https://github.com/unicamp-dl/quati

**HuggingFace:**  
https://huggingface.co/datasets/unicamp-dl/quati

**Artigo:**  
BUENO, Mirelle; DE OLIVEIRA, E. Seiti; NOGUEIRA, Rodrigo; LOTUFO, Roberto; PEREIRA, Jayr.  
*Quati: A Brazilian Portuguese Information Retrieval Dataset from Native Speakers.*  
STIL 2024.  
DOI: https://doi.org/10.5753/stil.2024.245426

**Uso no projeto:**  
Avaliação de modelos de embeddings via Similarity Search utilizando métricas como NDCG, MAP, Recall e Precision.

---

### Pirá

Dataset bilíngue Português–Inglês desenvolvido para Question Answering e Recuperação de Informação sobre o oceano e o litoral brasileiro.  
Inclui textos de suporte e QA validados por especialistas.

**Repositório:**  
https://github.com/C4AI/Pira

**Artigo:**  
PASCHOAL, André F. A. et al.  
*Pirá: A Bilingual Portuguese-English Dataset for Question-Answering about the Ocean.*  
CIKM 2021.  
DOI: https://doi.org/10.1145/3459637.3482012

**Uso no projeto:**  
Avaliação complementar em QA e comparação de desempenho entre modelos de linguagem.


## Resultados Obtidos

Os seguintes modelos foram avaliados:

### JurisTCU — Resultados (k=10)
| Modelo                                      | NDCG@10 | MAP@10 | Recall@10 | Precision@10 |
|---------------------------------------------|---------|--------|------------|---------------|
| BERTugues-Base                              | 0.00059 | 0.00007 | 0.00048 | 0.00067 |
| Bertimbau-Base                              | 0.01656 | 0.00483 | 0.01169 | 0.01333 |
| distiluse-base-multilingual-cased-v2        | 0.32347 | 0.15706 | 0.21420 | 0.25800 |
| paraphrase-multilingual-MiniLM-L12-v2       | 0.29629 | 0.13505 | 0.19146 | 0.22733 |
| paraphrase-multilingual-mpnet-base-v2       | 0.35264 | 0.17393 | 0.23209 | 0.27667 |
| all-mpnet-base-v2                           | 0.17470 | 0.06709 | 0.11318 | 0.13333 |

### Quati — Resultados (k=10)
| Modelo                                      | NDCG@10 | MAP@10 | Recall@10 | Precision@10 |
|---------------------------------------------|---------|---------|------------|---------------|
| BERTugues-Base                              | 0.00450 | 0.00077 | 0.00077 | 0.00200 |
| Bertimbau-Base                              | 0.03357 | 0.00796 | 0.02304 | 0.04000 |
| distiluse-base-multilingual-cased-v2        | 0.14294 | 0.04443 | 0.08502 | 0.13400 |
| paraphrase-multilingual-MiniLM-L12-v2       | 0.20332 | 0.07372 | 0.11422 | 0.20200 |
| paraphrase-multilingual-mpnet-base-v2       | 0.24685 | 0.09271 | 0.13385 | 0.23800 |
| all-mpnet-base-v2                           | 0.12479 | 0.04840 | 0.08779 | 0.11400 |

## Exemplos de Execução

A seguir são apresentados exemplos de uso do pipeline para avaliação com Sentence Transformers.  
Comandos adicionais por dataset podem ser encontrados em: datasets/<nome_do_dataset>/commands.txt

### 1. Execução Padrão (sem salvar ou carregar embeddings)

```bash
python3 runs/sent_transformer_exact_search.py \
    --config config/juristcu_retrieval.yml \
    --model sentence-transformers/paraphrase-multilingual-mpnet-base-v2 \
    --device cuda \
    --distance_metric cos_sim
```

### 2. Execução Salvando os Embeddings

```bash
python3 runs/sent_transformer_exact_search.py \
    --config config/juristcu_retrieval.yml \
    --model sentence-transformers/paraphrase-multilingual-mpnet-base-v2 \
    --device cuda \
    --distance_metric cos_sim \
    --save_embeddings \
    --embeddings_path output/juristcu/embeddings/
```

### 3. Execução Carregando Embeddings Existentes

```bash
python3 runs/sent_transformer_exact_search.py \
    --config config/juristcu_retrieval.yml \
    --model sentence-transformers/paraphrase-multilingual-mpnet-base-v2 \
    --device cuda \
    --distance_metric cos_sim \
    --load_embeddings \
    --corpus_embeddings_path output/juristcu/embeddings/documents-sentence-transformers/paraphrase-multilingual-mpnet-base-v2.npy \
    --query_embeddings_path output/juristcu/embeddings/queries-sentence-transformers/paraphrase-multilingual-mpnet-base-v2.npy
```

## Resultados Obtidos - LLM
Métricas recuperadas usando notebook presente no diretório llm_eval, usando o seguinte template de prompt.
```bash
Você é especialista em pescas. Você irá receber perguntas de dissertação e deve responder de maneira mais correta que conseguir em Português-Brasileiro. Sua resposta deve ser direta e sucinta.

Pergunta: {question}

Resposta:
```

| Modelo                                      | BLEU    | ROUGE   | 
|---------------------------------------------|---------|---------|
| Llama3:8b-fp16                              | 0.03106 | 0.09823 | 
| Qwen3:8b-fp16                               | 0.0342  | 0.1597  | 
