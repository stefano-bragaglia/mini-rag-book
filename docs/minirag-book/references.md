[🏠 Contents](index.md) · [← Previous: Appendix C — Answers](appendix-c-answers.md)

# References

Every entry was checked against its publisher's, its author's or arXiv's page while writing this book.

## Vector representations and embeddings

<a id="salton1975"></a>
**Salton 1975.** G. Salton, A. Wong, C. S. Yang. *A Vector Space Model for Automatic Indexing.* Communications of the ACM 18(11), 613–620, 1975. [doi:10.1145/361219.361220](https://doi.org/10.1145/361219.361220). The vector space model for retrieval: documents as vectors, compared by closeness.
Cited in: [Chapter 1](01-what-is-an-embedding.md)

<a id="mikolov2013"></a>
**Mikolov 2013.** T. Mikolov, K. Chen, G. Corrado, J. Dean. *Efficient Estimation of Word Representations in Vector Space.* ICLR Workshop, 2013. [arXiv:1301.3781](https://arxiv.org/abs/1301.3781). word2vec.
Cited in: [Chapter 1](01-what-is-an-embedding.md), [Chapter 2](02-making-embeddings.md)

<a id="reimers2019"></a>
**Reimers 2019.** N. Reimers, I. Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP 2019, 3982–3992. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084). Sentence encoders trained on pairs.
Cited in: [Chapter 1](01-what-is-an-embedding.md), [Chapter 2](02-making-embeddings.md)

<a id="vandenoord2018"></a>
**van den Oord 2018.** A. van den Oord, Y. Li, O. Vinyals. *Representation Learning with Contrastive Predictive Coding.* 2018. [arXiv:1807.03748](https://arxiv.org/abs/1807.03748). Introduces the InfoNCE loss.
Cited in: [Chapter 2](02-making-embeddings.md), [Chapter 3](03-vectors-in-minidb.md), [Chapter 12](12-tuning.md)

<a id="hu2021"></a>
**Hu 2021.** E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
Cited in: [Chapter 2](02-making-embeddings.md), [Chapter 12](12-tuning.md)

## Retrieval, fusion and evaluation

<a id="robertson2009"></a>
**Robertson 2009.** S. Robertson, H. Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval 3(4), 333–389, 2009. [doi:10.1561/1500000019](https://doi.org/10.1561/1500000019).
Cited in: [Chapter 1](01-what-is-an-embedding.md), [Chapter 2](02-making-embeddings.md), [Chapter 8](08-chunking-and-hybrid-search.md)

<a id="cormack2009"></a>
**Cormack 2009.** G. V. Cormack, C. L. A. Clarke, S. Büttcher. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009, 758–759. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114).
Cited in: [Chapter 8](08-chunking-and-hybrid-search.md)

<a id="jarvelin2002"></a>
**Järvelin 2002.** K. Järvelin, J. Kekäläinen. *Cumulated Gain-Based Evaluation of IR Techniques.* ACM Transactions on Information Systems 20(4), 422–446, 2002. [doi:10.1145/582415.582418](https://doi.org/10.1145/582415.582418). nDCG.
Cited in: [Chapter 5](05-measuring-retrieval.md)

<a id="thakur2021"></a>
**Thakur 2021.** N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, I. Gurevych. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks, 2021. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663).
Cited in: [Chapter 2](02-making-embeddings.md), [Chapter 5](05-measuring-retrieval.md)

<a id="muennighoff2022"></a>
**Muennighoff 2022.** N. Muennighoff, N. Tazi, L. Magne, N. Reimers. *MTEB: Massive Text Embedding Benchmark.* EACL 2023. [arXiv:2210.07316](https://arxiv.org/abs/2210.07316).
Cited in: [Chapter 2](02-making-embeddings.md), [Chapter 5](05-measuring-retrieval.md)

## Approximate search

<a id="malkov2018"></a>
**Malkov 2018.** Yu. A. Malkov, D. A. Yashunin. *Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs.* IEEE TPAMI 42(4), 824–836. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320). HNSW.
Cited in: [Chapter 6](06-fast-search-hnsw.md)

## RAG and its evaluation

<a id="lewis2020"></a>
**Lewis 2020.** P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 33, 9459–9474, 2020.
Cited in: [Chapter 10](10-rag-pipeline.md)

<a id="es2023"></a>
**Es 2023.** S. Es, J. James, L. Espinosa-Anke, S. Schockaert. *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* EACL 2024 (System Demonstrations), 150–158. [arXiv:2309.15217](https://arxiv.org/abs/2309.15217).
Cited in: [Chapter 11](11-measuring-rag.md)

<a id="zheng2023"></a>
**Zheng 2023.** L. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 36, 2023. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685).
Cited in: [Chapter 11](11-measuring-rag.md), [Appendix C](appendix-c-answers.md)

## Software

* **minidb-book / mini-db-book**, the database this project builds on: <https://github.com/stefano-bragaglia/mini-db-book>.
* **mlx-embeddings** (GPL v3), **mlx-embeddings-lora** (MIT) and **mlx-lm**: see their PyPI and GitHub pages; their interfaces are the part of this book that could not be run where it was written.

---

[🏠 Contents](index.md)
