#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, ast, random, time
from datetime import datetime
from typing import Any, Dict, List

import dspy

# ------------------------------
# Fichiers d'entrée (modifiez si besoin)
# ------------------------------
PROMPT_PATH = "gepa.prompt.txt"  # votre fichier .prompt.txt
THEMES_PATH = "themes.txt"
SRC_TYPES_PATH = "types_de_sources_par_catégories.txt"

# ------------------------------
# Lecture des fichiers
# ------------------------------
def read_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

def read_themes(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]
    return [ln for ln in lines if ln]  # supprime lignes vides

def read_source_types_dict(path: str) -> Dict[str, List[str]]:
    # Le fichier contient un dictionnaire Python valide
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    return ast.literal_eval(content)

# ------------------------------
# Configuration du LM pour DSPy
# ------------------------------
def configure_lm(model_name: str = "gpt-4o-mini", temperature: float = 0.2):
    """
    Vous pouvez remplacer par un autre backend (ex. dspy.LlamaCpp, vLLM, etc.)
    selon votre infra. Ici : OpenAI, clé via OPENAI_API_KEY.
    """
    lm = dspy.OpenAI(model=model_name, max_tokens=1200, temperature=temperature)
    dspy.settings.configure(lm=lm)

# ------------------------------
# Création dynamique d'une Signature DSPy
# ------------------------------
def make_signature_from_prompt(prompt_text: str):
    """
    On fabrique une Signature minimaliste :
    - Entrées : theme, categorie, source_type
    - Sortie : json_str (le JSON brut demandé par votre prompt GEPA)
    La docstring de la Signature = le contenu du prompt GEPA.
    """
    class GenerateJSON(dspy.Signature):
        """{}""".format(prompt_text)
        theme: str = dspy.InputField(desc="thème principal")
        categorie: str = dspy.InputField(desc="catégorie demandée")
        source_type: str = dspy.InputField(desc="type de source")
        json_str: str = dspy.OutputField(desc="réponse JSON brut unique")
    return GenerateJSON

# ------------------------------
# Générateur minimal (DSPy Predict)
# ------------------------------
def build_compiled_generator(prompt_text: str):
    GenerateJSON = make_signature_from_prompt(prompt_text)
    predictor = dspy.Predict(GenerateJSON)

    def compiled_generator(*, categorie: str, theme: str, source_type: str | None) -> Dict[str, Any]:
        """
        Appelle le LLM via DSPy avec (theme, categorie, source_type) et
        retourne un dict Python (le JSON décodé).
        """
        # DSPy préfère des chaînes ; si None, passez une chaîne vide
        st_in = "" if source_type is None else str(source_type)

        out = predictor(theme=theme, categorie=categorie, source_type=st_in)

        # Le modèle doit renvoyer un JSON brut dans out.json_str
        txt = out.json_str if hasattr(out, "json_str") else str(out)
        # Nettoyage minimal (au cas où)
        txt = txt.strip()

        # Parse JSON
        try:
            obj = json.loads(txt)
        except Exception as e:
            # Fallback minimal si le modèle n'a pas respecté strictement le format
            obj = {
                "contenu": txt,
                "theme": theme or "",
                "categorie": categorie or "synthese",
                "source_type": st_in or None,
                "date": datetime.now().strftime("%Y-%m-%d"),
                "url": None,
                "mots_cles": []
            }
        return obj

    return compiled_generator

# ------------------------------
# Main
# ------------------------------
def main():
    # 1) Charger données d'entrée
    prompt_text = read_prompt(PROMPT_PATH)
    themes = read_themes(THEMES_PATH)
    source_types_by_categorie = read_source_types_dict(SRC_TYPES_PATH)

    # 2) Configurer le LM (OpenAI par défaut)
    configure_lm(model_name="gpt-4o-mini", temperature=0.2)

    # 3) Construire le générateur DSPy minimal
    compiled_generator = build_compiled_generator(prompt_text)

    # 4) Préparer la génération (vos paramètres)
    generated_notes: List[Dict[str, Any]] = []
    output_path = "zettelkasten-100-gpt-4o-mini.txt"
    nbnotes = 100
    nbbatch = 5

    # La liste des catégories : à partir des clés du dict
    categories = list(source_types_by_categorie.keys())

    stime = time.time()
    with open(output_path, "w", encoding="utf-8") as f:
        for i in range(nbnotes):
            cat = random.choice(categories)
            st_list = source_types_by_categorie.get(cat, [])
            if not st_list:
                # Si jamais une catégorie n'a pas de source_type, forcer à None
                st = None
            else:
                st = random.choice(st_list)

            th = random.choice(themes)

            if i % nbbatch == 0 and i != 0:
                print(f"{i} / {nbnotes}  {(time.time()-stime):.2f}s")
                # Écrire le batch courant
                for gnote in generated_notes:
                    # JSON propre et UTF-8
                    f.write(json.dumps(gnote, ensure_ascii=False) + ",\n")
                generated_notes = []

            note = compiled_generator(categorie=cat, theme=th, source_type=st)

            # Post-normalisation légère (si vous voulez forcer ces champs)
            note["date"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            note["categorie"] = cat
            note["source_type"] = st
            note["theme"] = th

            generated_notes.append(note)

        # Écrire le dernier batch s'il en reste
        for gnote in generated_notes:
            f.write(json.dumps(gnote, ensure_ascii=False) + ",\n")

    print(f"Corpus sauvegardé en {(time.time()-stime):.2f}s dans {output_path}")

if __name__ == "__main__":
    main()
