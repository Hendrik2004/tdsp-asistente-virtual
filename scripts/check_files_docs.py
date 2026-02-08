"""Buscar documentos del directorio _files en el store."""
import json
from pathlib import Path

docs_path = Path(r"C:\tdsp_Asistente_Virtual\data\processed\rag_store\nomic-embed-text\docs.json")
if not docs_path.exists():
    print(f"docs.json not found at {docs_path}")
    exit(1)

with open(docs_path, encoding="utf-8") as f:
    docs = json.load(f)

files_docs = [x for x in docs if "_files" in (x.get("path", "") or x.get("source", "") or "")]

print(f"Total docs in store: {len(docs)}")
print(f"Docs from _files directories: {len(files_docs)}")
print("\nExamples of _files documents:")
for doc in files_docs[:15]:
    path = doc.get("path", "") or doc.get("source", "")
    text_preview = (doc.get("text", "") or "")[:100].replace("\n", " ")
    print(f"  - {path[-80:]}")
    print(f"    Text: {text_preview}...")
