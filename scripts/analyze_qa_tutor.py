#!/usr/bin/env python3
"""
Extrae estadísticas de los CSV QA y TUTOR para GPT-4o y genera tablas LaTeX.
"""
import os
import glob
import pandas as pd

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
os.chdir(EXAMPLES)

# Encontrar archivos
qa_files = glob.glob("*GPT*QA*.csv")
tutor_files = glob.glob("*GPT*TUTOR*.csv")
qa_result = [f for f in qa_files if "Resultados" in f and "QA" in f]
tutor_result = [f for f in tutor_files if "Resultados" in f and "TUTOR" in f]

def parse_results(path):
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    return df

def stats_for_profile(df, profile_name):
    profile_df = df[df["profile"] == profile_name] if "profile" in df.columns else df
    stats = {}
    if "damr_score" in profile_df.columns:
        s = pd.to_numeric(profile_df["damr_score"], errors="coerce")
        valid = s.dropna()
        stats["damr_mean"] = valid.mean()
        stats["damr_n"] = len(valid)
    if "elapsed_sec" in profile_df.columns:
        t = pd.to_numeric(profile_df["elapsed_sec"], errors="coerce")
        stats["time_mean"] = t.mean()
    for col in ["ragas_faithfulness", "ragas_answer_relevancy", "ragas_context_precision", "ragas_context_recall"]:
        if col in profile_df.columns:
            v = pd.to_numeric(profile_df[col], errors="coerce")
            stats[col.replace("ragas_", "")] = v.mean()
    return stats, profile_df

def main():
    print("Archivos QA:", qa_result)
    print("Archivos TUTOR:", tutor_result)
    
    qa_path = qa_result[0] if qa_result else None
    tutor_path = tutor_result[0] if tutor_result else None
    
    results = {}
    if qa_path:
        df_qa = parse_results(qa_path)
        stats_qa, _ = stats_for_profile(df_qa, "qa")
        results["QA"] = stats_qa
        print("\n=== QA (GPT-4o) ===")
        print("Rows:", len(df_qa))
        print("Models:", df_qa["model"].unique().tolist())
        for k, v in stats_qa.items():
            if isinstance(v, float) and pd.notna(v):
                print(f"  {k}: {v:.3f}")
    
    if tutor_path:
        df_tutor = parse_results(tutor_path)
        stats_tutor, _ = stats_for_profile(df_tutor, "tutor")
        results["TUTOR"] = stats_tutor
        print("\n=== TUTOR (GPT-4o) ===")
        print("Rows:", len(df_tutor))
        print("Models:", df_tutor["model"].unique().tolist())
        for k, v in stats_tutor.items():
            if isinstance(v, float) and pd.notna(v):
                print(f"  {k}: {v:.3f}")

    # Stats por modelo GPT-4o-mini
    df_qa = parse_results(qa_path) if qa_path else pd.DataFrame()
    df_tutor = parse_results(tutor_path) if tutor_path else pd.DataFrame()
    gpt_model = "openai/gpt-4o-mini"
    if qa_path:
        gpt_qa = df_qa[df_qa["model"] == gpt_model]
        if len(gpt_qa) > 0:
            s = pd.to_numeric(gpt_qa["damr_score"], errors="coerce").dropna()
            print(f"\n=== QA - {gpt_model} (n={len(gpt_qa)}) ===")
            print(f"  DAMR avg: {s.mean():.3f}")
            print(f"  Faithfulness: {pd.to_numeric(gpt_qa['ragas_faithfulness'], errors='coerce').mean():.3f}")
    if tutor_path:
        gpt_tutor = df_tutor[df_tutor["model"] == gpt_model]
        if len(gpt_tutor) > 0:
            s = pd.to_numeric(gpt_tutor["damr_score"], errors="coerce").dropna()
            print(f"\n=== TUTOR - {gpt_model} (n={len(gpt_tutor)}) ===")
            print(f"  DAMR avg: {s.mean():.3f}")

if __name__ == "__main__":
    main()
