# ChatGLM + RAG PDF: Lokaler Prototyp für PDF-Textstellenretrieval

[简体中文](README.md) | [English](README_EN.md) | Deutsch

Ein lokales Retrieval-Experiment für chinesische PDF-Dokumente: Text aus PDFs mit Textebene extrahieren, in Abschnitte zerlegen, mit Sentence Transformers kodieren und relevante Textstellen mittels FAISS sortieren.

**Implementiert ist die Retrieval-Stufe, kein vollständiges ChatGLM-Frage-Antwort-System.** ChatGLM-Antwortgenerierung, Zusammenfassung, Seitenreferenzen und OCR sind nicht implementiert. Die Kommandozeile gibt Originaltextstellen zurück, keine generierten Antworten.

## Repository-Struktur

| Pfad | Zweck |
|---|---|
| [scripts/build_index.py](scripts/build_index.py) | PDF → Textabschnitte → FAISS-Indexdatei |
| [scripts/query.py](scripts/query.py) | Bestehenden Index lesen und sortierte Textstellen zurückgeben |
| [pdf_parser.py](src/chatglm_rag/parser/pdf_parser.py) | Textextraktion mit pdfplumber |
| [faiss_index.py](src/chatglm_rag/index/faiss_index.py) | text2vec-base-chinese-Kodierung und IndexFlatL2 |
| [chatglm_rag.py](src/chatglm_rag/rag/chatglm_rag.py) | Von der CLI verwendete Retrieval-Funktion |
| [notebooks/01_prototype.ipynb](notebooks/01_prototype.ipynb) | Frühes PDF-Extraktionsbeispiel mit Ersatztext bei Fehlern, kein ausgeführtes QA-Notebook |
| [data/](data/) | Historisches PDF und Pickle-Index; keine Indizes ungeklärter Herkunft zum Testen verwenden |
| [setup.py](setup.py), [requirements.txt](requirements.txt) | Frühe Installationskonfiguration mit den folgenden Einschränkungen |

## Erste Schritte

### 1. Umgebung und Abhängigkeiten

Der Quellcode verwendet die Typannotationssyntax von Python 3.10+; eine isolierte Umgebung anlegen. Die ursprüngliche `requirements.txt` legt PyTorch für CUDA 12.8 fest und platziert `--index-url` in derselben Abhängigkeitszeile. Laut [pip-Spezifikation](https://pip.pypa.io/en/stable/reference/requirements-file-format/#global-options) ist dies eine globale Option, keine Indexeinstellung pro Paket. Die CUDA-Konfiguration nicht als plattformübergreifend voraussetzen.

Vorgeschlagene Einrichtung aus dem Quellcode (vollständige Abhängigkeitskombination und Modelldownload wurden beim Audit nicht validiert):

```bash
git clone https://github.com/roclee2692/chatglm-rag-pdf.git
cd chatglm-rag-pdf
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Zuerst PyTorch für die eigene Hardware laut offizieller Anleitung installieren, z. B.:
python -m pip install torch
# Der alte Importpfad benötigt LangChain-Schnittstellen vor Version 1.0:
python -m pip install pdfplumber "langchain<1" sentence-transformers faiss-cpu
export PYTHONPATH="$PWD/src"
# Windows PowerShell: $env:PYTHONPATH = "$PWD\src"
```

Die [offizielle PyTorch-Installationsanleitung](https://pytorch.org/get-started/locally/) und Plattformkompatibilität prüfen. Dies ist weder ein festgeschriebener Abhängigkeitssatz noch eine verifizierte vollständige Installation.

[setup.py](setup.py) nutzt `find_packages(where="src")`, während parser und index keine `__init__.py` besitzen. Der ausgeführte Paket-Suchtest lieferte lediglich `chatglm_rag` und `chatglm_rag.rag`. Eine Editable-Installation beweist nicht, dass ein Wheel diese Unterverzeichnisse enthält. Das Beispiel nutzt daher einen expliziten Quellpfad statt einer behaupteten validierten Paketierung.

### 2. Index erzeugen

Ein PDF mit Textebene verwenden, dessen Verarbeitung erlaubt ist. Explizite Pfade angeben, um den historischen absoluten Windows-Pfad und die Standardindexdatei zu vermeiden.

```bash
python scripts/build_index.py --pdf_path "/path/to/your.pdf" --out_path "data/index/my-document.pkl"
```

### 3. Textstellen abrufen

```bash
python scripts/query.py --index_path "data/index/my-document.pkl" --question "这篇文档主要讨论什么？"
```

Die CLI fordert fünf nächstgelegene Textstellen nach FAISS-L2-Abstand an, keine ChatGLM-Antwort. Beide Befehle verwenden standardmäßig die Modell-ID `shibing624/text2vec-base-chinese`. Beim ersten Laden kann ein Netzwerkdownload nötig sein; lokale Kodierung garantiert keine Offline-Erstinstallation. Der Index speichert keine Modellrevision. Für Indexierung und Abfrage denselben Modellstand nutzen und bei Modellwechsel neu indexieren.

## Retrieval-Ablauf und Grenzen

1. pdfplumber extrahiert Text aus Seiten mit Textebene und verbindet ihn. Ein vollständig textloses PDF verursacht einen Fehler. OCR und seitenbezogene Quellenangaben fehlen.
2. RecursiveCharacterTextSplitter verwendet 500 Zeichen pro Abschnitt mit 75 Zeichen Überlappung.
3. Sentence Transformers kodiert die Abschnitte, Embeddings werden für FAISS IndexFlatL2 (quadrierter euklidischer Abstand) in float32 konvertiert. Die [Sentence-Transformers-Konfiguration](https://huggingface.co/shibing624/text2vec-base-chinese/blob/main/sentence_bert_config.json) des Standardmodells begrenzt die Eingabe derzeit auf 128 Tokens; Zeichen und Tokens sind nicht gleichzusetzen. Lange Abschnitte können bei der Kodierung abgeschnitten, aber vollständig ausgegeben werden. Ein angezeigter Schlussabschnitt hat dann möglicherweise das Retrieval nicht beeinflusst. Dies ist eine Quellcode-/Konfigurationsgrenze, kein gemessener Recall-Verlust.
4. Bei festem top_k=5 und weniger als fünf Abschnitten kann FAISS mit -1 auffüllen; die negative Python-Indizierung wiederholt dann den letzten Abschnitt. Wiederholungen sind keine unabhängigen Treffer. Der isolierte Test hat dieses Verhalten reproduziert.
5. Die CLI nutzt `rag/chatglm_rag.py`; das separate [search.py](src/chatglm_rag/rag/search.py) importiert einen nicht definierten HFEmbedder und ist nicht der CLI-Einstieg.

## Indexsicherheit und Datenschutz

Das Pickle enthält **extrahierte Originaltextstellen und FAISS-Daten, nicht nur Vektoren**. Keine Indizes privater PDFs veröffentlichen oder Indizes ungeklärter Herkunft wiederverwenden. Nur vertrauenswürdige Daten mit Pickle deserialisieren; siehe [offizielle Python-Dokumentation](https://docs.python.org/3/library/pickle.html). Tests mit neu erzeugten synthetischen Dokumenten in einem temporären Verzeichnis durchführen. Herkunft und Rechte des historischen Beispiels und Indexes wurden hier nicht verifiziert.

## Audit- und Teststatus

- Unter Python 3.12 extrahierte der tatsächliche Parser Text aus einem neu erzeugten synthetischen zweiseitigen PDF.
- Mit FAISS 1.16.1 und einem **deterministischen Ersatzencoder ausschließlich zu Testzwecken** wurden die tatsächlichen Index- und Retrieval-Funktionen sowie das Schreiben/Lesen eines neuen synthetischen Pickles geprüft. Bei sechs Abschnitten stand der erwartete Treffer auf Platz eins der Top-5; bei zwei Abschnitten und fünf angeforderten Treffern wurde der letzte wiederholt.
- Kein echtes text2vec-Modell heruntergeladen oder ausgeführt, kein mitgeliefertes Pickle geladen. Vollständige CLI, CUDA, Wheel und echte semantische Relevanz nicht validiert.
- [tests/test_index.py](tests/test_index.py) ist leer und die CI-Datei ist ein Platzhalter; beides belegt keine bestandenen Tests.

## Lizenz

Die [LICENSE](LICENSE) im Hauptverzeichnis enthält MIT-Lizenztext mit Platzhaltern für Copyright-Jahr und Rechteinhaber; unverändert bei diesem Dokumentationsaudit. Modell-, Bibliotheks- und Beispiel-PDF-Lizenzen separat prüfen; die Repository-Lizenz bestätigt keine Rechte an Ausgangsmaterialien.
