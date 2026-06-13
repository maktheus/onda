# Onda — Plano de Engenharia (v0)

> Documento vivo. Define **como** o esqueleto que anda (v0) será construído: decisões de
> arquitetura, estrutura de módulos, fronteira multiplataforma, fases de execução e o que
> deliberadamente fica de fora.
>
> Status: rascunho inicial · Linguagem do projeto: pt-BR · Codinome: **Onda** (placeholder)

---

## 1. Objetivo do v0 e definição de pronto

**Objetivo:** busca semântica on-device, ponta a ponta, **iOS + Android com uma única API
Kotlin Multiplatform (KMP)**, rodando **offline**.

```kotlin
Onda.index(documentos)
val resultados = Onda.query("como cancelar minha assinatura")
// resultados rankeados por significado · offline · iOS + Android
```

**Pronto quando (Definition of Done do v0):**

- [ ] `index()` + `query()` funcionam pela mesma API em `commonMain`.
- [ ] Roda em **aparelho real Android** e **aparelho real iOS**, em **modo avião**.
- [ ] Embeddings gerados on-device por um modelo pequeno quantizado.
- [ ] Resultados rankeados por similaridade de cosseno; frases semanticamente próximas
      rankeiam acima das distantes (validado por teste).
- [ ] Sem chamada de rede em nenhum ponto do caminho de `index`/`query`.

**Não é meta do v0:** lançar, publicar no Maven Central, OTA de modelo, geração (RAG),
Core ML, multimodal, dashboard. Ver §10.

---

## 2. Decisões de arquitetura (o coração do plano)

Cinco decisões que destravam o v0. A regra é **minimizar a divergência entre plataformas**
para que a promessa "uma API, dois sistemas" seja viável já na primeira semana.

### D1 — ONNX Runtime nas **duas** plataformas no v0 (Core ML fica para depois)

O ponto mais difícil de KMP + IA on-device é a inferência ser específica de plataforma.
A maneira mais rápida de ter algo andando nos dois aparelhos é usar **o mesmo runtime, o
mesmo arquivo de modelo, o mesmo pré/pós-processamento** dos dois lados:

- **Android:** `onnxruntime-android` (AAR), com aceleração via NNAPI/XNNPACK.
- **iOS:** ONNX Runtime via C API (`onnxruntime-c`) com `cinterop` do Kotlin/Native.

Core ML rankeia melhor em performance/bateria no iOS, mas é uma **otimização**, não um
pré-requisito. Trazê-lo agora dobraria a superfície de integração (outro formato de modelo,
outro tokenizer wiring, outro caminho de teste) bem no começo. **Decisão: ONNX dos dois
lados no v0;** Core ML entra como backend alternativo depois do esqueleto andar.

> Esta é a decisão isolada de maior impacto: transforma "meses" em "semanas".

### D2 — Tokenizer WordPiece em Kotlin puro (`commonMain`)

O all-MiniLM usa tokenizer WordPiece (BERT uncased). Em vez de amarrar bindings nativos de
tokenização (divergentes e mais pesados), implementamos **WordPiece em Kotlin puro** no
`commonMain`, carregando `vocab.txt`. Vantagens: tokenização **idêntica** nos dois sistemas,
100% offline, testável sem aparelho, sem dependência nativa. WordPiece é simples o bastante
(normalização → split básico → maior-prefixo guloso contra o vocabulário).

### D3 — Vector store: em memória primeiro, SQLDelight em seguida

- **v0 inicial:** store em memória (`List<(id, texto, FloatArray)>`) + cosseno por força
  bruta. É o caminho mais curto para "o esqueleto anda".
- **v0 final / persistência:** **SQLDelight** (SQL nativo de KMP), vetor guardado como
  `BLOB` (ByteArray de floats). Escolhido sobre Room por ser mais maduro em KMP (Room tem
  suporte KMP recente, mas SQLDelight é o idiomático). Mesma interface `VectorStore`, então
  trocar o backend não toca a API pública.

### D4 — Modelo: all-MiniLM-L6-v2, INT8, 384-dim, mean-pooling + L2-norm

- ~22M params, 384 dimensões, ~14MB quantizado em INT8.
- Pós-processamento: **mean-pooling** sobre os tokens (ponderado pela attention mask) +
  **normalização L2**. Com vetores L2-normalizados, cosseno = produto interno (mais barato).
- Família consagrada para sentence embeddings; export ONNX e quantização são bem trilhados.

![Similaridade de cosseno: a intuição geométrica (ângulo entre vetores) e a curva cos(θ), de +1 (igual) a −1 (oposto).](cosine_similarity.png)

> **Por que normalizar (L2):** com `‖A‖ = ‖B‖ = 1`, o denominador da fórmula do cosseno some
> e `cos(θ) = A·B` — só um produto escalar (uma multiplicação e uma soma por dimensão, sem
> divisão nem raiz quadrada). Num celular offline, é o que mantém a busca rápida e leve.
> Figura reproduzível via `docs/plot_cosine.py`.

### D5 — Modelo **embarcado** no app no v0 (entrega OTA é feature paga, v2)

No v0 o `.onnx` e o `vocab.txt` vão nos assets/resources do app de exemplo. Download e
atualização de modelo via OTA são exatamente a "dor operacional" que vira o tier **Pro**
(v2) — não construir agora.

---

## 3. Estrutura de módulos e repositório

```
onda/
├─ onda-core/                 # módulo KMP — o produto
│  ├─ src/commonMain/         # API pública, VectorStore, cosseno, tokenizer, orquestração
│  ├─ src/commonTest/         # testes da lógica pura (sem aparelho)
│  ├─ src/androidMain/        # backend ONNX (Android)
│  ├─ src/androidUnitTest/
│  └─ src/iosMain/            # backend ONNX (iOS, cinterop com a C API)
├─ onda-models/               # vocab.txt, helpers de carregamento/quantização, scripts de export
├─ samples/
│  ├─ android-demo/           # app Android consumindo onda-core
│  └─ ios-demo/               # app iOS (Xcode) consumindo o XCFramework
├─ docs/                      # este plano, ADRs, benchmarks
├─ gradle/libs.versions.toml  # version catalog
├─ README.md
└─ LICENSE                    # Apache 2.0
```

**Build:** Gradle + plugin Kotlin Multiplatform. iOS distribuído como **XCFramework**
(consumido por SPM ou CocoaPods no `ios-demo`).

---

## 4. A fronteira `expect`/`actual` (API e contrato)

Tudo que é lógica pura vive no `commonMain`. O único ponto específico de plataforma é a
inferência do modelo, isolado atrás de uma interface fina:

```kotlin
// commonMain — contrato de inferência
internal interface EmbeddingBackend {
    val dimension: Int
    fun embed(tokenIds: IntArray, attentionMask: IntArray): FloatArray // já mean-pooled + L2
}

// commonMain — fábrica resolvida por plataforma
internal expect fun createEmbeddingBackend(model: ModelHandle): EmbeddingBackend
```

```kotlin
// androidMain → OrtSession (onnxruntime-android)
// iosMain     → C API do ONNX Runtime via cinterop
```

API pública (estável, mínima):

```kotlin
object Onda {
    fun configure(config: OndaConfig)           // aponta modelo + vocab, escolhe store
    suspend fun index(documents: List<Document>)
    suspend fun query(text: String, topK: Int = 5): List<SearchResult>
    fun clear()
}

data class Document(val id: String, val text: String, val metadata: Map<String,String> = emptyMap())
data class SearchResult(val document: Document, val score: Float)
```

Tudo abaixo de `Onda` (tokenizer, pooling, store, cosseno, top-k) é `commonMain` e
testável sem aparelho. Só `embed()` cruza a fronteira nativa.

---

## 5. Pipeline técnico

**index(documentos):**
1. Para cada doc: normaliza texto → **WordPiece** → `tokenIds` + `attentionMask`.
2. `backend.embed(...)` → vetor 384-dim (mean-pooled, L2-normalizado).
3. Persiste `(id, texto, vetor, metadata)` no `VectorStore`.

**query(texto, topK):**
1. Tokeniza e embeda a query (mesmo caminho do index).
2. Cosseno (= dot product, pois normalizado) contra todos os vetores do store.
3. Ordena desc, retorna top-K `SearchResult`.

---

## 6. Fases de execução (mapeadas às semanas 1–4 do v0)

### Fase 0 — Scaffolding (início da semana 1)
- Projeto Gradle KMP, `libs.versions.toml`, esqueleto dos módulos.
- `LICENSE` (Apache 2.0), `README` stub, `.gitignore` (KMP/Gradle/Xcode).
- CI (GitHub Actions): compila `commonMain`/`androidMain` + roda `commonTest`.

### Fase 1 — Núcleo em Kotlin puro, sem ML (semana 1) — **totalmente testável**
- Tipos: `Document`, `SearchResult`, `TokenizedInput`.
- Tokenizer **WordPiece** + carga de `vocab.txt` + testes.
- **Cosseno** + top-K + testes.
- `VectorStore` em memória + testes.
- Fachada `Onda` ligada a um **embedder fake** (vetores determinísticos) para validar o
  fluxo `index→query` inteiro em `commonTest`, sem modelo.

### Fase 2 — Backend de embedding real (semana 2) — **risco técnico nº1**
- `EmbeddingBackend` expect/actual.
- **Android:** carregar MiniLM INT8 via ONNX Runtime, mean-pool + L2-norm.
- **iOS:** mesmo modelo via C API + `cinterop` (ver §7 — fazer um *spike* antes).
- Teste de integração: frases similares rankeiam acima de frases distantes.

### Fase 3 — Persistência (semana 3)
- Schema SQLDelight (`documents` + vetor como `BLOB`).
- Trocar store em memória por store SQLite atrás da mesma interface.

### Fase 4 — Samples em aparelho real (semana 3–4)
- `android-demo` e `ios-demo`: indexar alguns docs, caixa de busca, lista rankeada.
- **Validar em modo avião, em hardware real** (a definição de pronto).

### Fase 5 — Polimento do v0 (semana 4)
- Empacotamento do modelo nos assets/resources.
- Benchmarks: latência de query, uso de memória, tamanho do app.
- Docs mínimos + ADRs das decisões D1–D5.

---

## 7. Risco técnico nº1: ONNX Runtime no iOS via KMP

A peça mais incerta é o **`cinterop`** do Kotlin/Native com a **C API** do ONNX Runtime no
iOS: escrever o `.def`, linkar a lib estática dentro do XCFramework e gerenciar memória do
lado nativo. **Mitigação:** fazer um *spike* isolado **no início da Fase 2** — só carregar o
modelo e embedar uma frase fixa via cinterop — antes de qualquer outra coisa do iOS. Se o
cinterop se mostrar custoso demais, o plano B é Core ML só no iOS (adianta D1), mantendo a
mesma interface `EmbeddingBackend`.

---

## 8. Testes e CI

- **`commonTest`** (sem aparelho): tokenizer (casos conhecidos do BERT), cosseno, top-K,
  fluxo `index→query` com embedder fake. É o grosso da rede de segurança.
- **Integração por plataforma:** dimensionalidade do vetor, propriedade de ranqueamento
  semântico (similar > distante), determinismo.
- **CI (GitHub Actions):** build + `commonTest` em todo push; build Android. Build iOS exige
  runner macOS (adicionar quando a Fase 2 estabilizar).

---

## 9. Perguntas em aberto (decisões suas) — com recomendação

1. **Empacotamento do modelo no v0** → *Recomendo embarcar no app* (mais simples; OTA é v2).
2. **Pisos de plataforma** → *Recomendo Android `minSdk 26` (NNAPI/XNNPACK) e iOS 15+.*
3. **Modelo do v0** → *Recomendo all-MiniLM-L6-v2 INT8* (384-dim). Multilíngue (E5-small)
   pode entrar no v1 se o público-alvo exigir PT/ES forte.
4. **Distribuição iOS do sample** → SPM ou CocoaPods? *Recomendo XCFramework + SPM.*
5. **Nome definitivo** → seguir com "Onda" como placeholder até decidir.

Sem bloquear: assumo as recomendações acima como default e sigo, salvo orientação contrária.

---

## 10. Fora de escopo no v0 (explícito)

OTA de modelo · Core ML · geração/RAG · multimodal · dashboard/analytics · publicação no
Maven Central · SLM local. Tudo isso é v1+/v2 conforme o roadmap — manter o v0 enxuto é o
que torna "o esqueleto andar" alcançável em 4 semanas.

---

## 11. Próximo passo proposto

Aprovado o plano, começo pela **Fase 0 + Fase 1** (scaffolding KMP + núcleo Kotlin puro
testável com embedder fake) — é a base de menor risco e gera código revisável rápido,
sem depender ainda da integração nativa do modelo.
```