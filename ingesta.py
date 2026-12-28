from google import genai
from google.genai import types, errors
from pypdf import PdfReader
from dotenv import load_dotenv
import os
import chromadb
import time
import json
import logging
import hashlib

logging.disable(logging.WARNING)

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

cliente_chroma = chromadb.PersistentClient(path="./chroma_db")
coleccion = cliente_chroma.get_or_create_collection(name="libros_historia")
archivo_registro = "libros_procesados.json"

def dividir_en_chunks(texto, tamano_chunk = 1000, solapamiento = 200):
    chunks = []
    inicio = 0
    while inicio < len(texto):
        fin = inicio + tamano_chunk
        chunks.append(texto[inicio:fin])
        inicio += tamano_chunk - solapamiento
    return chunks

def embed_con_reintentos(textos, task_type, intentos_maximos = 4):
    for intento in range(intentos_maximos):
        try:
            resultado = client.models.embed_content(
                model = "gemini-embedding-001",
                contents = textos,
                config=types.EmbedContentConfig(task_type=task_type)
            )
            return [e.values for e in resultado.embeddings]
        except errors.ClientError as e:
            if e.code == 429:
                espera = 65
                print(f"Límite de cuota alcanzado, esperando {espera}s (intento {intento + 1}/{intentos_maximos})...")
                time.sleep(espera)
            else:
                raise
    return None

def cargar_registro():
    if os.path.exists(archivo_registro):
        with open(archivo_registro, "r") as f:
            return json.load(f)
    return []

def guardar_en_registro(nombre_archivo):
    registro = cargar_registro()
    registro.append(nombre_archivo)
    with open(archivo_registro, "w") as f:
        json.dump(registro, f)

def calcular_hash(ruta):
    sha = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(bloque)
    return sha.hexdigest()

libros_ya_procesados = cargar_registro()
carpeta_libros = "libros"

hashes_vistos = {}
for nombre in libros_ya_procesados:
    ruta = os.path.join(carpeta_libros, nombre)
    if os.path.exists(ruta):
        hashes_vistos[calcular_hash(ruta)] = nombre

for nombre_archivo in os.listdir(carpeta_libros):
    if not nombre_archivo.endswith(".pdf"):
        continue

    if nombre_archivo in libros_ya_procesados:
        print(f"Omitido (ya procesado): {nombre_archivo}")
        continue

    ruta_completa = os.path.join(carpeta_libros, nombre_archivo)

    hash_archivo = calcular_hash(ruta_completa)
    if hash_archivo in hashes_vistos:
        print(f"Omitido (duplicado de '{hashes_vistos[hash_archivo]}'): {nombre_archivo}")
        continue
    hashes_vistos[hash_archivo] = nombre_archivo

    try: 
        lector = PdfReader(ruta_completa)
        texto_completo = ""
        for pagina in lector.pages:
            texto_completo += pagina.extract_text() or ""
    except Exception as e:
        print(f"No se pudo leer '{nombre_archivo}': {e}. Saltando este libro.")
        continue

    chunks = dividir_en_chunks(texto_completo)

    ids_esperados = [f"{nombre_archivo}_chunk_{i}" for i in range(len(chunks))]
    existentes = coleccion.get(ids=ids_esperados)
    ids_ya_guardados = set(existentes["ids"])

    if ids_ya_guardados:
        print(f"Retomando '{nombre_archivo}': {len(ids_ya_guardados)}/{len(chunks)} chunks ya guardados.")

    cuota_agotada = False

    TAMANO_LOTE = 100
    pendientes = [(i, c) for i, c in enumerate(chunks) if f"{nombre_archivo}_chunk_{i}" not in ids_ya_guardados]

    for inicio in range(0, len(pendientes), TAMANO_LOTE):
        lote = pendientes[inicio:inicio + TAMANO_LOTE]
        textos = [c for _, c in lote]

        vectores = embed_con_reintentos(textos, "RETRIEVAL_DOCUMENT")
        if vectores is None:
            print(f"Cuota agotada. Deteniendo en '{nombre_archivo}', chunk {lote[0][0]}.")
            cuota_agotada = True
            break
        
        coleccion.upsert(
            ids = [f"{nombre_archivo}_chunk_{i}" for i, _ in lote],
            embeddings = vectores,
            documents = textos,
            metadatas = [{"libro": nombre_archivo}] * len(lote)
        )
        print(f" {nombre_archivo}: {inicio + len(lote)}/{len(pendientes)} chunks")
        time.sleep(60)

    if cuota_agotada:
        break

    guardar_en_registro(nombre_archivo)
    print(f"Procesado: {nombre_archivo} ({len(chunks)} chunks)")