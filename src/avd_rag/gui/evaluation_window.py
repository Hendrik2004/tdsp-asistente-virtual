"""
Interfaz gráfica de evaluación para el Asistente Virtual Educativo RAG.
Incluye comparación de modelos, métricas RAGAS y DAMR, y evaluación masiva.

Fallos típicos del RAG que reflejan las métricas:
- Retrieval: context_precision/context_recall en 0 → store, embeddings o chunks;
  si el modelo responde "no encuentro en contexto", el contexto recuperado no contiene la respuesta.
- Faithfulness en 0: el modelo no se apoya en el contexto (o el contexto está corrupto/no textual).
- Contextos con contenido base64/binario: revisar ingestión y filtrado de documentos.
"""

from __future__ import annotations

import base64
import io
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
from typing import Optional, List, Dict, Any, Tuple
import dataclasses
import threading
import json
import csv
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from avd_rag.rag import rag_query
from avd_rag.rag.generator import detect_profile_from_question
from avd_rag.config.models import GEN_MODEL_DEFAULT, CANDIDATE_GEN_MODELS, JUDGE_MODEL_DEFAULT, EMBED_MODEL
from avd_rag.evaluation.llm_judge import (
    ask_judge,
    build_judge_prompt,
    context_to_str,
    is_no_context_answer,
    is_damr_invalid,
    compute_damr_score,
    get_scored_dimensions,
)
from avd_rag.evaluation.ragas_metrics import compute_ragas_metrics_for_pipeline, RAGAS_METRIC_KEYS
from avd_rag.utils.logging import get_logger
from avd_rag.utils.parallel_eval import ParallelEvaluator, BatchOptimizer, estimate_time, EvaluationResult

logger = get_logger(__name__)


def _safe_nanmean(arr) -> float:
    """Media ignorando NaN; devuelve 0.0 si la lista está vacía o todos son NaN (evita RuntimeWarning)."""
    if not arr:
        return 0.0
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0 or np.all(np.isnan(a)):
        return 0.0
    return float(np.nanmean(a))


def _ragas_eval_failed(ragas: Dict[str, Any]) -> bool:
    """True si RAGAS falló (TimeoutError u otra excepción). No incluir en promedios (0 ≠ fallo)."""
    if not ragas or not isinstance(ragas, dict):
        return True
    meta = ragas.get("_meta") or {}
    return bool(meta.get("evaluate_error") or meta.get("error"))


def _first_context_preview(contexts: List[Any], max_chars: int = 300) -> str:
    """Primer contexto como texto para log diagnóstico."""
    if not contexts:
        return "NO CONTEXT"
    c0 = contexts[0]
    if isinstance(c0, dict):
        t = (c0.get("text") or "").strip()
    else:
        t = str(c0).strip()
    if not t:
        return "NO CONTEXT"
    return (t[:max_chars] + "...") if len(t) > max_chars else t


def _log_retrieval_chunks(contexts: List[Any], max_lines_preview: int = 1) -> None:
    """
    Log de los chunks recuperados: score, source_path, chunk_id, primera y última línea.
    Para confirmar el síntoma (CTX0 irrelevante) y depurar retrieval.
    """
    if not contexts:
        logger.info("Retrieval diagnóstico: sin contextos")
        return
    for i, c in enumerate(contexts):
        if not isinstance(c, dict):
            continue
        score = c.get("score", "")
        path = c.get("path") or c.get("source") or ""
        chunk_id = c.get("chunk_id", "")
        text = (c.get("text") or "").strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        first_line = (lines[0][:80] + "…") if lines and len(lines[0]) > 80 else (lines[0] if lines else "")
        last_line = (lines[-1][:80] + "…") if len(lines) > 1 and len(lines[-1]) > 80 else (lines[-1] if len(lines) > 1 else "(mismo)")
        logger.info(
            "Retrieval chunk %d | score=%s | path=%s | chunk_id=%s | first_line=%s | last_line=%s",
            i + 1,
            score,
            path[:80] + "…" if len(path) > 80 else path,
            chunk_id,
            first_line[:80] if first_line else "",
            last_line[:80] if last_line else "",
        )


# Diagnóstico DAMR 100%: una vez por sesión loguear labels vs desired para detectar
# caching/fallback/prompt leakage (si labels == desired siempre → sospecha).
_damr_diagnostic_logged: bool = False


def _log_damr_diagnostic_once(damr_metrics: Dict[str, Any], profile: str, question_preview: str = "") -> None:
    """Log un caso real de labels vs desired para diagnosticar DAMR 100% falso."""
    global _damr_diagnostic_logged
    if _damr_diagnostic_logged or not damr_metrics or is_damr_invalid(damr_metrics):
        return
    from avd_rag.evaluation.llm_judge import _desired_for_profile, get_scored_dimensions
    per = damr_metrics.get("per_model", [])
    if not per:
        return
    labels = per[0].get("labels", {}) or {}
    desired = _desired_for_profile(profile)
    scored_dims = list(get_scored_dimensions(profile))
    matches = [d for d in scored_dims if labels.get(d) == desired.get(d)]
    all_identical = len(matches) == len(scored_dims)
    logger.info(
        "DAMR diagnóstico (1º resultado válido) | profile=%s | scored_dims=%s | labels=%s | desired=%s | "
        "labels_identical_to_desired=%s | score_raw=%d/%d | question_preview=%s",
        profile,
        scored_dims,
        {k: labels.get(k) for k in scored_dims},
        {k: desired.get(k) for k in scored_dims},
        all_identical,
        len(matches),
        len(scored_dims),
        (question_preview or "")[:80],
    )
    _damr_diagnostic_logged = True  # noqa: PLW0603


class EvaluationGUI:
    """Ventana de evaluación y comparación de modelos."""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Evaluación y Comparación - Asistente Virtual RAG")
        self.root.geometry("1400x900")
        
        # Variables
        self.selected_models = []
        self.profile_mode = tk.StringVar(value="auto")
        self.top_k = tk.IntVar(value=12)
        self.calculate_damr = tk.BooleanVar(value=True)
        self.calculate_ragas = tk.BooleanVar(value=True)
        self.judge_model_var = tk.StringVar(value=JUDGE_MODEL_DEFAULT)
        self.is_processing = False
        
        # Variables de paralelización
        self.use_parallel = tk.BooleanVar(value=True)
        self.num_workers = tk.IntVar(value=BatchOptimizer.get_optimal_workers())
        
        # Almacenar resultados de evaluaciones
        self.evaluation_results = []
        # Una sola vez por run: log Q/GT/CTX0/answer para diagnóstico RAGAS
        self._ragas_diagnostic_logged = False
        # Guard: evitar disparar evaluación masiva más de una vez (doble click / doble callback)
        self._massive_running = False

        self._setup_ui()
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configurar grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Título
        title_label = ttk.Label(
            main_frame,
            text="Evaluación y Comparación de Modelos RAG",
            font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, pady=(0, 20), sticky=tk.W)
        
        # Panel de configuración
        self._create_config_panel(main_frame)
        
        # Notebook para diferentes secciones
        self.notebook = ttk.Notebook(main_frame)
        self.notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Pestaña 1: Evaluación única
        self._create_single_eval_tab()
        
        # Pestaña 2: Evaluación masiva
        self._create_batch_eval_tab()
        
        # Pestaña 3: Comparación de modelos
        self._create_comparison_tab()
        
        # Pestaña 4: Visualizaciones
        self._create_visualization_tab()
        
        # Barra de estado
        self.status_bar = ttk.Label(
            main_frame,
            text="Listo",
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        self.status_bar.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
    
    def _create_config_panel(self, parent):
        """Crea el panel de configuración."""
        config_frame = ttk.LabelFrame(parent, text="Configuración", padding="10")
        config_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(10, 10))
        
        # Selección de modelos
        ttk.Label(config_frame, text="Modelos:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        
        models_frame = ttk.Frame(config_frame)
        models_frame.grid(row=0, column=1, columnspan=3, sticky=tk.W)
        
        self.model_listbox = tk.Listbox(
            models_frame,
            selectmode=tk.MULTIPLE,
            height=4,
            width=40,
            exportselection=False
        )
        for model in CANDIDATE_GEN_MODELS:
            self.model_listbox.insert(tk.END, model)
        
        # Binding para actualizar estimación cuando cambian modelos
        self.model_listbox.bind('<<ListboxSelect>>', lambda e: self._update_time_estimate())
        
        self.model_listbox.pack(side=tk.LEFT)
        
        models_scroll = ttk.Scrollbar(models_frame, orient=tk.VERTICAL, command=self.model_listbox.yview)
        self.model_listbox.configure(yscrollcommand=models_scroll.set)
        models_scroll.pack(side=tk.LEFT, fill=tk.Y)
        
        # Perfil
        ttk.Label(config_frame, text="Perfil:").grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        profile_combo = ttk.Combobox(
            config_frame,
            textvariable=self.profile_mode,
            values=["auto", "tutor", "qa", "qa_strict"],
            state="readonly",
            width=15
        )
        profile_combo.grid(row=1, column=1, sticky=tk.W, pady=(10, 0))
        profile_combo.bind("<<ComboboxSelected>>", lambda e: self._on_profile_changed())
        
        # Top-K
        ttk.Label(config_frame, text="Top-K:").grid(row=1, column=2, sticky=tk.W, padx=(20, 5), pady=(10, 0))
        topk_spin = ttk.Spinbox(
            config_frame,
            from_=1,
            to=20,
            textvariable=self.top_k,
            width=10
        )
        topk_spin.grid(row=1, column=3, sticky=tk.W, pady=(10, 0))
        
        # Checkboxes para métricas
        ttk.Checkbutton(
            config_frame,
            text="Calcular DAMR",
            variable=self.calculate_damr
        ).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(10, 0))
        
        self.ragas_checkbtn = ttk.Checkbutton(
            config_frame,
            text="Calcular RAGAS (solo QA/qa_strict, fase post-batch \u2192 no paralelo)",
            variable=self.calculate_ragas
        )
        self.ragas_checkbtn.grid(row=2, column=2, columnspan=2, sticky=tk.W, pady=(10, 0))
        self._on_profile_changed()  # Estado inicial según perfil
        
        # Modelo juez: DAMR y RAGAS (LLM-as-a-Judge). Valor por defecto: JUDGE_MODEL_DEFAULT (o AVD_RAG_JUDGE_MODEL).
        ttk.Label(config_frame, text="Modelo juez (DAMR + RAGAS):").grid(row=3, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.judge_model_combo = ttk.Combobox(
            config_frame,
            textvariable=self.judge_model_var,
            values=CANDIDATE_GEN_MODELS,
            state="readonly",
            width=28
        )
        self.judge_model_combo.grid(row=3, column=1, columnspan=2, sticky=tk.W, pady=(10, 0))
    
    def _create_single_eval_tab(self):
        """Crea la pestaña de evaluación única."""
        single_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(single_frame, text="Evaluación Única")
        
        single_frame.columnconfigure(0, weight=1)
        single_frame.rowconfigure(1, weight=1)
        
        # Frame de pregunta y ground truth
        input_frame = ttk.LabelFrame(single_frame, text="Entrada", padding="10")
        input_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        input_frame.columnconfigure(1, weight=1)
        
        # Pregunta
        ttk.Label(input_frame, text="Pregunta:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.single_question_entry = ttk.Entry(input_frame, width=60)
        self.single_question_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        
        # Ground truth
        ttk.Label(input_frame, text="Ground Truth (opcional):").grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=(10, 0))
        self.single_ground_truth_text = scrolledtext.ScrolledText(
            input_frame,
            height=3,
            wrap=tk.WORD,
            font=("Arial", 10)
        )
        self.single_ground_truth_text.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Botón evaluar
        ttk.Button(
            input_frame,
            text="Evaluar",
            command=self._on_single_eval
        ).grid(row=0, column=2, rowspan=2, padx=(10, 0))
        
        # Notebook para resultados
        results_notebook = ttk.Notebook(single_frame)
        results_notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Pestaña de respuestas
        response_frame = ttk.Frame(results_notebook, padding="10")
        results_notebook.add(response_frame, text="Respuestas")
        response_frame.columnconfigure(0, weight=1)
        response_frame.rowconfigure(0, weight=1)
        
        self.single_response_text = scrolledtext.ScrolledText(
            response_frame,
            wrap=tk.WORD,
            font=("Arial", 10),
            state=tk.DISABLED
        )
        self.single_response_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Pestaña de métricas RAGAS
        self._create_ragas_metrics_tab(results_notebook)
        
        # Pestaña de métricas DAMR
        self._create_damr_metrics_tab(results_notebook)
    
    def _create_ragas_metrics_tab(self, parent):
        """Crea la pestaña de métricas RAGAS."""
        ragas_frame = ttk.Frame(parent, padding="10")
        parent.add(ragas_frame, text="Métricas RAGAS")
        ragas_frame.columnconfigure(0, weight=1)
        ragas_frame.rowconfigure(0, weight=1)
        
        # Treeview para RAGAS
        self.ragas_tree = ttk.Treeview(
            ragas_frame,
            columns=("faithfulness", "answer_relevancy", "context_precision", "context_recall"),
            show="tree headings",
            height=12
        )
        self.ragas_tree.heading("#0", text="Modelo")
        self.ragas_tree.heading("faithfulness", text="Faithfulness")
        self.ragas_tree.heading("answer_relevancy", text="Answer Relevancy")
        self.ragas_tree.heading("context_precision", text="Context Precision")
        self.ragas_tree.heading("context_recall", text="Context Recall")
        
        self.ragas_tree.column("#0", width=200)
        self.ragas_tree.column("faithfulness", width=150)
        self.ragas_tree.column("answer_relevancy", width=150)
        self.ragas_tree.column("context_precision", width=150)
        self.ragas_tree.column("context_recall", width=150)
        
        ragas_scroll = ttk.Scrollbar(ragas_frame, orient=tk.VERTICAL, command=self.ragas_tree.yview)
        self.ragas_tree.configure(yscrollcommand=ragas_scroll.set)
        
        self.ragas_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        ragas_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
    
    def _create_damr_metrics_tab(self, parent):
        """Crea la pestaña de métricas DAMR."""
        damr_frame = ttk.Frame(parent, padding="10")
        parent.add(damr_frame, text="Métricas DAMR")
        damr_frame.columnconfigure(0, weight=1)
        damr_frame.rowconfigure(0, weight=1)
        
        # Treeview para DAMR
        self.damr_tree = ttk.Treeview(
            damr_frame,
            columns=("valor", "deseado", "estado"),
            show="tree headings",
            height=12
        )
        self.damr_tree.heading("#0", text="Dimensión")
        self.damr_tree.heading("valor", text="Valor")
        self.damr_tree.heading("deseado", text="Deseado")
        self.damr_tree.heading("estado", text="Estado")
        
        self.damr_tree.column("#0", width=200)
        self.damr_tree.column("valor", width=150)
        self.damr_tree.column("deseado", width=150)
        self.damr_tree.column("estado", width=100)
        
        damr_scroll = ttk.Scrollbar(damr_frame, orient=tk.VERTICAL, command=self.damr_tree.yview)
        self.damr_tree.configure(yscrollcommand=damr_scroll.set)
        
        self.damr_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        damr_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
    
    def _create_batch_eval_tab(self):
        """Crea la pestaña de evaluación masiva."""
        batch_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(batch_frame, text="Evaluación Masiva")
        
        batch_frame.columnconfigure(0, weight=1)
        # Cambiar peso para evitar que parallel_frame se expanda demasiado
        batch_frame.rowconfigure(0, weight=0)  # load_frame - tamaño fijo
        batch_frame.rowconfigure(1, weight=0)  # parallel_frame - tamaño fijo  
        batch_frame.rowconfigure(2, weight=1)  # results_frame - expansible
        
        # Frame de carga de archivo
        load_frame = ttk.LabelFrame(batch_frame, text="Cargar Preguntas", padding="10")
        load_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Label(load_frame, text="Formato esperado: CSV o JSON con columnas 'question' y 'ground_truth' (opcional)").grid(
            row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 10)
        )
        
        self.batch_file_path = tk.StringVar()
        ttk.Entry(load_frame, textvariable=self.batch_file_path, width=60, state="readonly").grid(
            row=1, column=0, sticky=(tk.W, tk.E), padx=(0, 10)
        )
        
        ttk.Button(load_frame, text="Cargar Archivo", command=self._select_batch_file).grid(
            row=1, column=1, padx=(0, 10)
        )
        
        ttk.Button(load_frame, text="Iniciar Evaluación", command=self._on_batch_eval).grid(
            row=1, column=2
        )
        
        # Frame de opciones de paralelización - USANDO GRID PURO
        parallel_frame = ttk.LabelFrame(batch_frame, text="Opciones de Paralelización", padding="10")
        parallel_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # IMPORTANTE: Usar grid() en todo, nunca pack() en parallel_frame
        
        # Fila 0: Checkbox
        ttk.Checkbutton(
            parallel_frame,
            text="Procesamiento paralelo (RECOMENDADO)",
            variable=self.use_parallel,
            command=self._update_time_estimate
        ).grid(row=0, column=0, columnspan=5, sticky=tk.W, pady=(0, 10))
        
        # Fila 1: Workers
        ttk.Label(parallel_frame, text="Workers:").grid(row=1, column=0, sticky=tk.W, padx=(0, 10))
        
        ttk.Button(parallel_frame, text="-", width=3, 
                   command=lambda: self._change_workers(-1)).grid(row=1, column=1, padx=(0, 5))
        
        self.worker_entry = ttk.Entry(parallel_frame, textvariable=self.num_workers, width=5, justify=tk.CENTER)
        self.worker_entry.grid(row=1, column=2, padx=5)
        self.worker_entry.bind('<FocusOut>', lambda e: self._validate_workers())
        self.worker_entry.bind('<Return>', lambda e: self._validate_workers())
        
        ttk.Button(parallel_frame, text="+", width=3,
                   command=lambda: self._change_workers(1)).grid(row=1, column=3, padx=(5, 10))
        
        ttk.Label(parallel_frame, text=f"(recomendado: {BatchOptimizer.get_optimal_workers()})",
                  foreground="gray").grid(row=1, column=4, sticky=tk.W)
        
        # Advertencia de workers (inicialmente oculta)
        self.workers_warning_label = ttk.Label(
            parallel_frame,
            text="ADVERTENCIA: Más de 4 workers pueden causar timeouts en Ollama",
            foreground="orange",
            font=("TkDefaultFont", 8)
        )
        self.workers_warning_label.grid(row=1, column=5, sticky=tk.W, padx=(10, 0))
        self.workers_warning_label.grid_remove()  # Oculto por defecto
        
        # Validar workers inicial para mostrar advertencia si es necesario
        self._validate_workers()
        
        # Fila 2: Estimación de tiempo
        self.time_estimate_label = ttk.Label(
            parallel_frame,
            text="Carga un archivo y selecciona modelos para ver la estimación",
            foreground="blue",
            wraplength=500
        )
        self.time_estimate_label.grid(row=2, column=0, columnspan=5, sticky=tk.W, pady=(10, 10))
        
        # Área de resultados - tamaño reducido para evitar traslape
        results_frame = ttk.LabelFrame(batch_frame, text="Resultados", padding="10")
        results_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
        self.batch_results_text = scrolledtext.ScrolledText(
            results_frame,
            wrap=tk.WORD,
            font=("Courier", 9),
            height=15,  # Altura reducida de ~25 a 15 líneas
            state=tk.DISABLED
        )
        self.batch_results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Botón de exportar
        ttk.Button(
            results_frame,
            text="Exportar Resultados",
            command=self._export_batch_results
        ).grid(row=1, column=0, pady=(10, 0), sticky=tk.W)
    
    def _create_comparison_tab(self):
        """Crea la pestaña de comparación de modelos."""
        comparison_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(comparison_frame, text="Comparación")
        
        comparison_frame.columnconfigure(0, weight=1)
        comparison_frame.rowconfigure(0, weight=1)
        
        # Treeview para comparación
        self.comparison_tree = ttk.Treeview(
            comparison_frame,
            columns=("pregunta", "respuesta", "ragas_avg", "damr_score", "tiempo"),
            show="tree headings"
        )
        self.comparison_tree.heading("#0", text="Modelo")
        self.comparison_tree.heading("pregunta", text="Pregunta")
        self.comparison_tree.heading("respuesta", text="Respuesta (preview)")
        self.comparison_tree.heading("ragas_avg", text="RAGAS Promedio")
        self.comparison_tree.heading("damr_score", text="DAMR (X/n)")
        self.comparison_tree.heading("tiempo", text="Tiempo (s)")
        
        self.comparison_tree.column("#0", width=200)
        self.comparison_tree.column("pregunta", width=200)
        self.comparison_tree.column("respuesta", width=300)
        self.comparison_tree.column("ragas_avg", width=100)
        self.comparison_tree.column("damr_score", width=100)
        self.comparison_tree.column("tiempo", width=80)
        
        comparison_scroll = ttk.Scrollbar(comparison_frame, orient=tk.VERTICAL, command=self.comparison_tree.yview)
        self.comparison_tree.configure(yscrollcommand=comparison_scroll.set)
        
        self.comparison_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        comparison_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Botones
        button_frame = ttk.Frame(comparison_frame)
        button_frame.grid(row=1, column=0, pady=(10, 0), sticky=tk.W)
        
        ttk.Button(button_frame, text="Limpiar", command=self._clear_comparison).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="Exportar", command=self._export_comparison).pack(side=tk.LEFT)
    
    def _create_visualization_tab(self):
        """Crea la pestaña de visualizaciones."""
        viz_frame = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(viz_frame, text="Visualizaciones")
        
        viz_frame.columnconfigure(0, weight=1)
        viz_frame.rowconfigure(1, weight=1)
        
        # Frame contenedor para todos los botones (más compacto)
        buttons_container = ttk.Frame(viz_frame)
        buttons_container.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(5, 10))
        
        # Primera fila de botones
        controls_frame = ttk.Frame(buttons_container)
        controls_frame.grid(row=0, column=0, sticky=tk.W, pady=2)
        
        ttk.Button(controls_frame, text="Gráfica RAGAS", command=self._plot_ragas).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame, text="Gráfica DAMR", command=self._plot_damr).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame, text="Comparar Modelos", command=self._plot_model_comparison).pack(side=tk.LEFT, padx=2)
        
        # Segunda fila de botones
        controls_frame2 = ttk.Frame(buttons_container)
        controls_frame2.grid(row=1, column=0, sticky=tk.W, pady=2)
        
        ttk.Button(controls_frame2, text="Dimensiones DAMR", command=self._plot_damr_dimensions).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame2, text="Radar DAMR", command=self._plot_damr_radar).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame2, text="Dashboard", command=self._show_dashboard).pack(side=tk.LEFT, padx=2)
        
        # Tercera fila - Velocímetros
        controls_frame3 = ttk.Frame(buttons_container)
        controls_frame3.grid(row=2, column=0, sticky=tk.W, pady=2)
        
        ttk.Button(controls_frame3, text="Velocímetro RAG", command=self._plot_rag_speedometer).pack(side=tk.LEFT, padx=2)
        ttk.Button(controls_frame3, text="Velocímetros DAMR", command=self._plot_damr_speedometers).pack(side=tk.LEFT, padx=2)
        
        # Cuarta fila - Exportar
        controls_frame4 = ttk.Frame(buttons_container)
        controls_frame4.grid(row=3, column=0, sticky=tk.W, pady=2)
        ttk.Button(controls_frame4, text="Exportar todos los gráficos a HTML", command=self._export_all_graphs_to_html).pack(side=tk.LEFT, padx=2)
        
        # Canvas para gráficas
        canvas_frame = ttk.Frame(viz_frame)
        canvas_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)
        
        # Configurar pesos para que el canvas se expanda
        viz_frame.rowconfigure(1, weight=1)
        
        self.viz_canvas_frame = canvas_frame
    
    def _select_batch_file(self):
        """Abre diálogo para seleccionar archivo de preguntas."""
        filename = filedialog.askopenfilename(
            title="Seleccionar archivo de preguntas",
            filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            self.batch_file_path.set(filename)
            self._update_time_estimate()
    
    def _change_workers(self, delta):
        """Cambia el número de workers (usado por botones +/-)."""
        current = self.num_workers.get()
        new_value = max(1, min(16, current + delta))
        self.num_workers.set(new_value)
        # Validar y mostrar advertencia si es necesario
        self._validate_workers()
    
    def _on_profile_changed(self):
        """En modo tutor no se calcula RAGAS; habilita/deshabilita el checkbox según el perfil."""
        if not hasattr(self, 'ragas_checkbtn'):
            return
        profile = self.profile_mode.get()
        if profile == "tutor":
            self.ragas_checkbtn.config(state=tk.DISABLED)
            self.calculate_ragas.set(False)
        else:
            self.ragas_checkbtn.config(state=tk.NORMAL)
    
    def _validate_workers(self):
        """Valida que el número de workers esté en rango 1-16 y muestra advertencia si > 4."""
        try:
            value = self.num_workers.get()
            if value < 1:
                self.num_workers.set(1)
            elif value > 16:
                self.num_workers.set(16)
            
            # Mostrar/ocultar advertencia según número de workers
            if hasattr(self, 'workers_warning_label'):
                if value > 4:
                    self.workers_warning_label.grid()
                else:
                    self.workers_warning_label.grid_remove()
            
            self._update_time_estimate()
        except Exception:
            self.num_workers.set(4)  # Valor por defecto
            if hasattr(self, 'workers_warning_label'):
                self.workers_warning_label.grid_remove()
            self._update_time_estimate()
    
    def _update_time_estimate(self):
        """Actualiza la estimación de tiempo basada en preguntas y modelos seleccionados."""
        try:
            file_path = self.batch_file_path.get()
            if not file_path:
                self.time_estimate_label.config(
                    text="Carga un archivo de preguntas para ver la estimación de tiempo"
                )
                return
            
            # Contar preguntas
            questions = self._load_questions_file(file_path)
            num_questions = len(questions)
            
            # Contar modelos seleccionados
            selected_indices = self.model_listbox.curselection()
            num_models = len(selected_indices)
            
            if num_questions == 0:
                self.time_estimate_label.config(
                    text="ADVERTENCIA: No se encontraron preguntas válidas en el archivo"
                )
                return
            
            if num_models == 0:
                self.time_estimate_label.config(
                    text=f"Archivo cargado: {num_questions} preguntas | Selecciona al menos un modelo"
                )
                return
            
            # Calcular estimación
            if self.use_parallel.get():
                estimate = estimate_time(
                    num_questions=num_questions,
                    num_models=num_models,
                    avg_time_per_eval=8.0,
                    num_workers=self.num_workers.get(),
                )
                
                time_text = (
                    f"{estimate['total_evaluations']} evals → "
                    f"{estimate['parallel_minutes']:.1f}min ({self.num_workers.get()} workers) | "
                    f"Ahorro: {estimate['time_saved_minutes']:.1f}min ({estimate['speedup']:.1f}x)"
                )
            else:
                estimate = estimate_time(
                    num_questions=num_questions,
                    num_models=num_models,
                    avg_time_per_eval=8.0,
                    num_workers=1,
                )
                time_text = (
                    f"{estimate['total_evaluations']} evals → "
                    f"{estimate['sequential_minutes']:.1f}min | "
                    f"Activa paralelo: {estimate['speedup']:.1f}x más rápido"
                )
            
            self.time_estimate_label.config(text=time_text)
            
        except Exception as e:
            logger.debug(f"Error actualizando estimación: {e}")
    
    def _on_single_eval(self):
        """Maneja la evaluación única."""
        if self.is_processing:
            return
        
        question = self.single_question_entry.get().strip()
        if not question:
            messagebox.showwarning("Advertencia", "Por favor, ingresa una pregunta.")
            return
        
        selected_indices = self.model_listbox.curselection()
        if not selected_indices:
            messagebox.showwarning("Advertencia", "Por favor, selecciona al menos un modelo.")
            return

        # Usar los nombres mostrados en el listbox (evita desincronización índice/nombre en la GUI)
        selected_models = [self.model_listbox.get(i) for i in selected_indices]
        selected_models = [m for m in selected_models if m in CANDIDATE_GEN_MODELS]
        if not selected_models:
            messagebox.showwarning("Advertencia", "Selección de modelos no válida. Elige al menos un modelo de la lista.")
            return

        # Validar modelos antes de evaluar
        invalid_models = self._validate_models(selected_models)
        
        if invalid_models:
            models_to_install = list(invalid_models.keys())
            missing_list = "\n".join([f"  • {m}: {r}" for m, r in invalid_models.items()])
            install_msg = (
                f"Los siguientes modelos NO están instalados correctamente:\n\n{missing_list}\n\n"
                f"¿Deseas instalarlos automáticamente ahora?"
            )
            
            user_wants_install = messagebox.askyesno(
                "Modelos Faltantes",
                install_msg,
                icon='question'
            )
            
            if user_wants_install:
                def install_and_continue():
                    try:
                        progress_window = tk.Toplevel(self.root)
                        progress_window.title("Instalando Modelos")
                        progress_window.geometry("500x300")
                        progress_window.transient(self.root)
                        progress_window.grab_set()
                        
                        progress_text = scrolledtext.ScrolledText(
                            progress_window,
                            wrap=tk.WORD,
                            height=15,
                            font=("Courier", 9)
                        )
                        progress_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
                        
                        def update_progress(model, status, message):
                            progress_text.insert(tk.END, f"[{status.upper()}] {model}: {message}\n")
                            progress_text.see(tk.END)
                            progress_window.update()
                        
                        install_results = self._install_missing_models(
                            models_to_install,
                            progress_callback=update_progress
                        )
                        
                        failed = [m for m, success in install_results.items() if not success]
                        success_count = sum(1 for s in install_results.values() if s)
                        
                        if failed:
                            error_summary = f"\n\nInstalación completada:\n"
                            error_summary += f"  ✓ Exitosos: {success_count}/{len(models_to_install)}\n"
                            error_summary += f"  ✗ Fallidos: {len(failed)}/{len(models_to_install)}\n"
                            progress_text.insert(tk.END, error_summary)
                            progress_text.see(tk.END)
                            messagebox.showwarning("Instalación Parcial", 
                                f"Se instalaron {success_count} de {len(models_to_install)} modelos.")
                        else:
                            progress_text.insert(tk.END, f"\n\n✓ Todos los modelos instalados correctamente.\n")
                            progress_text.see(tk.END)
                            messagebox.showinfo("Instalación Exitosa", 
                                f"Todos los modelos se instalaron correctamente.")
                        
                        def close_and_continue():
                            progress_window.destroy()
                            # Revalidar y continuar con evaluación única (usar nombres, no índices)
                            remaining_invalid = self._validate_models(selected_models)
                            if not remaining_invalid:
                                ground_truth = self.single_ground_truth_text.get("1.0", tk.END).strip()
                                ground_truth = ground_truth if ground_truth else None
                                self.is_processing = True
                                self.status_bar.config(text="Evaluando...")
                                thread = threading.Thread(
                                    target=self._process_single_eval,
                                    args=(question, ground_truth, selected_models),
                                    daemon=True
                                )
                                thread.start()
                            else:
                                self.is_processing = False
                                self.status_bar.config(text="Listo")
                        
                        ttk.Button(progress_window, text="Cerrar", command=close_and_continue).pack(pady=10)
                        
                    except Exception as e:
                        logger.exception(f"Error durante instalación: {e}")
                        messagebox.showerror("Error", f"Error durante la instalación:\n{str(e)}")
                        self.is_processing = False
                
                install_thread = threading.Thread(target=install_and_continue, daemon=True)
                install_thread.start()
                return
            else:
                self.is_processing = False
                return
        
        ground_truth = self.single_ground_truth_text.get("1.0", tk.END).strip()
        ground_truth = ground_truth if ground_truth else None
        
        self.is_processing = True
        self.status_bar.config(text="Evaluando...")
        self.root.update()
        
        thread = threading.Thread(
            target=self._process_single_eval,
            args=(question, ground_truth, selected_models),
            daemon=True
        )
        thread.start()
    
    def _process_single_eval(self, question: str, ground_truth: Optional[str], selected_models: List[str]):
        """Procesa la evaluación única en un hilo separado. selected_models: nombres de modelo (los que muestra el listbox)."""
        try:
            results = []
            for model in selected_models:
                logger.info(f"Evaluando con modelo: {model}")
                
                # Detectar perfil
                profile = self.profile_mode.get()
                if profile == "auto":
                    profile = detect_profile_from_question(question)
                
                # Ejecutar RAG
                result = rag_query(
                    query=question,
                    model=model,
                    k=self.top_k.get(),
                    k_retrieve=20,
                    profile=profile,
                )
                
                # Calcular métricas RAGAS (en modo tutor no se usa RAGAS; solo DAMR)
                ragas_metrics = {}
                if self.calculate_ragas.get() and profile != "tutor":
                    try:
                        logger.info(f"Calculando RAGAS (eval. única) para {len(selected_models)} modelos...")
                        contexts = result.get("context", [])
                        logger.info(f"   Contextos disponibles: {len(contexts)}")
                        logger.info(f"   Ground truth disponible: {ground_truth is not None}")
                        logger.info(f"   Perfil: {profile}")
                        
                        # RAGAS debe evaluar raw_answer (contenido puro); fallback a answer por compatibilidad
                        answer_text = result.get("raw_answer") or result.get("answer") or ""
                        judge_model = self.judge_model_var.get()
                        # Diagnóstico: una vez por run, imprimir juez y Q/GT/CTX0/answer
                        if not self._ragas_diagnostic_logged:
                            logger.info("RAGAS usando modelo juez: %s", judge_model)
                            _log_retrieval_chunks(contexts)
                            gt_preview = (ground_truth or "")[:200]
                            ctx_preview = _first_context_preview(contexts, 300)
                            logger.info(
                                "RAGAS diagnóstico (1ª pregunta) | Q: %s | GT: %s | CTX0: %s | CTX_N: %s | answer: %s",
                                question[:150] if question else "",
                                gt_preview,
                                ctx_preview,
                                len(contexts),
                                (answer_text or "")[:200],
                            )
                            self._ragas_diagnostic_logged = True
                        ragas_metrics = compute_ragas_metrics_for_pipeline(
                            question=question,
                            answer=answer_text,
                            contexts=contexts,
                            ground_truth=ground_truth,
                            judge_model=judge_model,
                            embed_model=EMBED_MODEL,
                            profile=profile,  # RAGAS adaptado por perfil
                        )
                        
                        if ragas_metrics:
                            logger.info(f"RAGAS completado: {ragas_metrics}")
                        else:
                            logger.warning(f"RAGAS retornó métricas vacías")
                    except Exception as e:
                        logger.error(f"Error calculando RAGAS: {e}", exc_info=True)
                
                # Calcular métricas DAMR (no llamar juez si la respuesta indica "no contexto")
                damr_metrics = {}
                if self.calculate_damr.get():
                    try:
                        ctx = result.get("context", [])
                        ans = result.get("raw_answer") or result.get("answer") or ""
                        if is_no_context_answer(ans, ctx):
                            damr_metrics = {"per_model": [], "no_context_answer": True}
                            logger.info("DAMR omitido para %s: respuesta tipo 'no encuentro en contexto'", model)
                        else:
                            judge_model = self.judge_model_var.get()
                            logger.info("DAMR calculando (juez=%s) para modelo %s", judge_model, model)
                            ctx_str = context_to_str(ctx)
                            candidates = [{
                                "model": model,
                                "raw_answer": ans,
                                "styled_answer": result.get("styled_answer", ""),
                            }]
                            judge_prompt = build_judge_prompt(question, ctx_str, candidates, profile=profile)
                            damr_metrics = ask_judge(judge_prompt, judge_model=judge_model)
                            if is_damr_invalid(damr_metrics):
                                logger.warning(
                                    "DAMR inválido para %s: %s",
                                    model,
                                    damr_metrics.get("parse_error") or damr_metrics.get("judge_error") or "per_model vacío",
                                )
                            else:
                                logger.info("DAMR OK para %s (per_model len=%d)", model, len(damr_metrics.get("per_model", [])))
                    except Exception as e:
                        logger.warning(f"Error calculando DAMR: {e}")
                
                results.append({
                    "model": model,
                    "profile": profile,
                    "result": result,
                    "ragas_metrics": ragas_metrics,
                    "damr_metrics": damr_metrics,
                })
            
            self.root.after(0, self._update_single_eval_results, results)
            
        except Exception as e:
            err_msg = str(e)
            logger.exception(f"Error en evaluación: {e}")
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("Error", f"Error en evaluación:\n{msg}"))
            self.is_processing = False
    
    def _update_single_eval_results(self, results: List[Dict[str, Any]]):
        """Actualiza los resultados de evaluación única."""
        # Actualizar respuestas
        self.single_response_text.config(state=tk.NORMAL)
        self.single_response_text.delete("1.0", tk.END)
        
        for res in results:
            model = res["model"]
            answer = res["result"].get("styled_answer", "")
            elapsed = res["result"].get("elapsed_sec", 0)
            
            self.single_response_text.insert(tk.END, f"{'='*80}\n")
            self.single_response_text.insert(tk.END, f"Modelo: {model} | Tiempo: {elapsed:.2f}s\n")
            self.single_response_text.insert(tk.END, f"{'='*80}\n\n")
            self.single_response_text.insert(tk.END, f"{answer}\n\n\n")
        
        self.single_response_text.config(state=tk.DISABLED)
        
        # Actualizar métricas RAGAS
        self._update_ragas_tree(results)
        
        # Actualizar métricas DAMR: usar el primer resultado con DAMR válido (si el primero es no_context, mostrar otro)
        if results:
            damr_to_show = None
            for res in results:
                dm = res.get("damr_metrics", {})
                if dm and not is_damr_invalid(dm):
                    damr_to_show = (dm, res["profile"])
                    break
            if damr_to_show is None:
                damr_to_show = (results[0]["damr_metrics"], results[0]["profile"])
            self._update_damr_tree(damr_to_show[0], damr_to_show[1])
        
        # Agregar a resultados de evaluación para comparación
        self.evaluation_results.extend(results)
        self._update_comparison_tree()
        
        self.is_processing = False
        self.status_bar.config(text="Evaluación completada")
    
    def _update_ragas_tree(self, results: List[Dict[str, Any]]):
        """Actualiza el árbol de métricas RAGAS."""
        # Limpiar
        for item in self.ragas_tree.get_children():
            self.ragas_tree.delete(item)
        
        for res in results:
            model = res["model"]
            ragas = res.get("ragas_metrics", {})
            
            faith = ragas.get("faithfulness", "N/A")
            ans_rel = ragas.get("answer_relevancy", "N/A")
            ctx_prec = ragas.get("context_precision", "N/A")
            ctx_rec = ragas.get("context_recall", "N/A")
            
            # Formatear valores
            def fmt(v):
                if isinstance(v, (int, float)):
                    return f"{v:.4f}"
                return str(v)
            
            self.ragas_tree.insert("", tk.END, text=model, values=(
                fmt(faith), fmt(ans_rel), fmt(ctx_prec), fmt(ctx_rec)
            ))
    
    def _update_damr_tree(self, damr_metrics: Dict[str, Any], profile: str):
        """Actualiza el árbol de métricas DAMR."""
        # Limpiar
        for item in self.damr_tree.get_children():
            self.damr_tree.delete(item)
        
        if not damr_metrics or "error" in damr_metrics or is_damr_invalid(damr_metrics):
            err = (damr_metrics or {}).get("judge_error") or (damr_metrics or {}).get("parse_error") or (damr_metrics or {}).get("error") or "No hay métricas"
            self.damr_tree.insert("", tk.END, text="Inválido", values=("", "", str(err)))
            return

        _log_damr_diagnostic_once(damr_metrics, profile)
        
        from avd_rag.evaluation.llm_judge import _desired_for_profile, get_scored_dimensions

        per_model = damr_metrics.get("per_model", [])
        if not per_model:
            self.damr_tree.insert("", tk.END, text="Sin datos", values=("", "", "No hay datos"))
            return

        labels = per_model[0].get("labels", {})
        desired = _desired_for_profile(profile)
        scored_dims = list(get_scored_dimensions(profile))

        # Solo las 6 dimensiones DAMR del score (groundedness va con RAGAS)
        dimension_names = {
            "revealing_answer": "Revelación de Respuesta",
            "providing_guidance": "Provisión de Guía",
            "actionability": "Accionabilidad",
            "coherence": "Coherencia",
            "tutor_tone": "Tono del Tutor",
            "human_likeness": "Semejanza Humana",
        }

        for dim in scored_dims:
            valor_raw = labels.get(dim)
            valor = valor_raw if valor_raw is not None else "N/A"
            deseado = desired.get(dim)
            deseado_display = deseado if deseado is not None else "N/A"
            
            if deseado and valor_raw == deseado:
                estado = "OK"
            elif deseado is None or valor_raw is None:
                estado = "-"
            else:
                estado = "✗ Diff"
            
            dim_name = dimension_names.get(dim, dim)
            self.damr_tree.insert("", tk.END, text=dim_name, values=(str(valor), deseado_display or "-", estado))
    
    def _validate_models(self, models: List[str]) -> Dict[str, str]:
        """
        Valida que los modelos estén correctamente instalados en Ollama.
        
        Returns:
            Dict con modelos inválidos y la razón: {model_name: reason}
        """
        import subprocess
        invalid = {}
        
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode != 0:
                logger.warning("No se pudo ejecutar 'ollama list'")
                return {}  # No validar si falla el comando
            
            # Parsear output de ollama list
            lines = result.stdout.strip().split('\n')
            if len(lines) < 2:
                return {}  # No hay modelos
            
            # Crear diccionario de modelos instalados {nombre: tamaño}
            installed = {}
            for line in lines[1:]:  # Saltar header
                parts = line.split()
                if len(parts) >= 2:
                    model_name = parts[0]
                    size = parts[-1]  # Último campo es SIZE
                    installed[model_name] = size
            
            # Validar cada modelo solicitado
            for model in models:
                # Modelos externos (por ejemplo, openai/...) NO se validan vía Ollama.
                # Se asume que se consumen por API y no requieren instalación local.
                if model.startswith("openai/"):
                    logger.debug("Modelo externo detectado (no se valida con ollama list): %s", model)
                    continue

                if model not in installed:
                    invalid[model] = "Modelo no encontrado"
                elif installed[model] == '-':
                    invalid[model] = "Modelo registrado pero no descargado (SIZE: -)"
            
            if invalid:
                logger.warning(f"Modelos inválidos detectados: {invalid}")
            
            return invalid
            
        except subprocess.TimeoutExpired:
            logger.error("Timeout ejecutando 'ollama list'")
            return {}
        except Exception as e:
            logger.error(f"Error validando modelos: {e}")
            return {}
    
    def _install_missing_models(self, models: List[str], progress_callback=None) -> Dict[str, bool]:
        """
        Instala automáticamente los modelos faltantes usando ollama pull.
        
        Args:
            models: Lista de modelos a instalar
            progress_callback: Función callback( modelo, estado, mensaje ) para actualizar progreso
        
        Returns:
            Dict con éxito de instalación: {model_name: success}
        """
        import subprocess
        results = {}
        
        for i, model in enumerate(models, 1):
            # Modelos externos (ej. openai/...) no se instalan con ollama.
            # Se marcan como "instalados" a efectos de la GUI, pero su disponibilidad
            # real depende de la API (OPENAI_API_KEY, cuota, etc.).
            if model.startswith("openai/"):
                logger.info("Modelo externo detectado; no requiere instalación local: %s", model)
                results[model] = True
                if progress_callback:
                    progress_callback(model, "completado", f"{model} es un modelo externo (API), no requiere instalación local")
                continue
            if progress_callback:
                progress_callback(model, "instalando", f"Instalando {model} ({i}/{len(models)})...")
            
            try:
                logger.info(f"Instalando modelo: {model}")
                # Ejecutar ollama pull con timeout largo (algunos modelos son grandes)
                result = subprocess.run(
                    ["ollama", "pull", model],
                    capture_output=True,
                    text=True,
                    timeout=3600  # 1 hora máximo
                )
                
                if result.returncode == 0:
                    results[model] = True
                    logger.info(f"Modelo {model} instalado correctamente")
                    if progress_callback:
                        progress_callback(model, "completado", f"{model} instalado correctamente")
                else:
                    results[model] = False
                    error_msg = result.stderr.strip() or result.stdout.strip()
                    logger.error(f"Error instalando {model}: {error_msg}")
                    if progress_callback:
                        progress_callback(model, "error", f"Error: {error_msg[:50]}")
                        
            except subprocess.TimeoutExpired:
                results[model] = False
                logger.error(f"Timeout instalando {model}")
                if progress_callback:
                    progress_callback(model, "error", "Timeout durante la instalación")
            except Exception as e:
                results[model] = False
                logger.error(f"Error instalando {model}: {e}")
                if progress_callback:
                    progress_callback(model, "error", f"Error: {str(e)[:50]}")
        
        return results
    
    def _update_comparison_tree(self):
        """Actualiza el árbol de comparación."""
        # Limpiar
        for item in self.comparison_tree.get_children():
            self.comparison_tree.delete(item)
        
        if not self.evaluation_results:
            return
        
        for res in self.evaluation_results:
            model = res["model"]
            result = res.get("result", {})
            ragas = res.get("ragas_metrics", {})
            
            # Calcular promedio RAGAS (excluir filas con TimeoutError/evaluate_error; 0 ≠ fallo)
            ragas_vals = []
            if not _ragas_eval_failed(ragas):
                ragas_vals = [ragas[k] for k in RAGAS_METRIC_KEYS if k in ragas and isinstance(ragas[k], (int, float))]
            ragas_avg = sum(ragas_vals) / len(ragas_vals) if ragas_vals else 0
            
            # Calcular score DAMR (NaN si inválido)
            damr = res.get("damr_metrics", {})
            if is_damr_invalid(damr):
                damr_display = "inválido"
            else:
                labels = damr["per_model"][0].get("labels", {})
                profile = res.get("profile", "tutor")
                damr_score, damr_denom = compute_damr_score(labels, profile)
                damr_display = f"{damr_score}/{damr_denom}"

            # RAGAS: mostrar 0.0000 cuando se computó y avg=0; N/A solo si no hay datos.
            ragas_display = f"{ragas_avg:.4f}" if ragas_vals else "N/A"
            
            # Obtener pregunta - puede venir del resultado o directamente
            question = res.get("question", self.single_question_entry.get())
            if len(question) > 50:
                question = question[:50] + "..."
            
            answer_preview = result.get("raw_answer", "")
            if len(answer_preview) > 100:
                answer_preview = answer_preview[:100] + "..."
            
            elapsed = result.get("elapsed_sec", 0)
            
            self.comparison_tree.insert("", tk.END, text=model, values=(
                question,
                answer_preview,
                ragas_display,
                damr_display,
                f"{elapsed:.2f}"
            ))
    
    def _on_batch_eval(self):
        """Inicia la evaluación masiva."""
        file_path = self.batch_file_path.get()
        if not file_path:
            messagebox.showwarning("Advertencia", "Por favor, selecciona un archivo.")
            return
        
        selected_indices = self.model_listbox.curselection()
        if not selected_indices:
            messagebox.showwarning("Advertencia", "Por favor, selecciona al menos un modelo.")
            return
        
        self.is_processing = True
        self.status_bar.config(text="Evaluación masiva en progreso...")
        
        thread = threading.Thread(
            target=self._process_batch_eval,
            args=(file_path, selected_indices),
            daemon=True
        )
        thread.start()
    
    def _process_batch_eval(self, file_path: str, model_indices):
        """Procesa la evaluación masiva (secuencial o paralela)."""
        if getattr(self, "_massive_running", False):
            logger.warning("Evaluación masiva ya está ejecutándose, ignorando trigger duplicado")
            return
        self._massive_running = True
        try:
            # Cargar preguntas
            questions = self._load_questions_file(file_path)
            
            if not questions:
                self.root.after(0, lambda: messagebox.showwarning("Advertencia", "No se encontraron preguntas válidas en el archivo."))
                self.is_processing = False
                return
            
            # Obtener lista de modelos
            models = [CANDIDATE_GEN_MODELS[idx] for idx in model_indices]
            
            # VALIDAR que los modelos estén instalados correctamente
            invalid_models = self._validate_models(models)
            if invalid_models:
                # Preparar lista de modelos a instalar
                models_to_install = list(invalid_models.keys())
                
                # Preguntar al usuario si desea instalar automáticamente
                missing_list = "\n".join([f"  • {m}: {r}" for m, r in invalid_models.items()])
                install_msg = (
                    f"Los siguientes modelos NO están instalados correctamente:\n\n{missing_list}\n\n"
                    f"¿Deseas instalarlos automáticamente ahora?\n\n"
                    f"Esto puede tomar varios minutos dependiendo del tamaño de los modelos."
                )
                
                # Usar askyesno para permitir cancelar
                user_wants_install = messagebox.askyesno(
                    "Modelos Faltantes",
                    install_msg,
                    icon='question'
                )
                
                if user_wants_install:
                    # Instalar modelos en un hilo separado para no bloquear la GUI
                    def install_and_continue():
                        try:
                            # Crear ventana de progreso
                            progress_window = tk.Toplevel(self.root)
                            progress_window.title("Instalando Modelos")
                            progress_window.geometry("500x300")
                            progress_window.transient(self.root)
                            progress_window.grab_set()
                            
                            progress_text = scrolledtext.ScrolledText(
                                progress_window,
                                wrap=tk.WORD,
                                height=15,
                                font=("Courier", 9)
                            )
                            progress_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
                            
                            def update_progress(model, status, message):
                                progress_text.insert(tk.END, f"[{status.upper()}] {model}: {message}\n")
                                progress_text.see(tk.END)
                                progress_window.update()
                            
                            # Instalar modelos
                            install_results = self._install_missing_models(
                                models_to_install,
                                progress_callback=update_progress
                            )
                            
                            # Verificar resultados
                            failed = [m for m, success in install_results.items() if not success]
                            success_count = sum(1 for s in install_results.values() if s)
                            
                            if failed:
                                error_summary = f"\n\nInstalación completada:\n"
                                error_summary += f"  ✓ Exitosos: {success_count}/{len(models_to_install)}\n"
                                error_summary += f"  ✗ Fallidos: {len(failed)}/{len(models_to_install)}\n\n"
                                error_summary += f"Modelos que fallaron:\n"
                                for m in failed:
                                    error_summary += f"  • {m}\n"
                                error_summary += f"\nPuedes intentar instalarlos manualmente con:\n"
                                error_summary += f"  ollama pull {failed[0]}"
                                
                                progress_text.insert(tk.END, error_summary)
                                progress_text.see(tk.END)
                                messagebox.showwarning(
                                    "Instalación Parcial",
                                    f"Se instalaron {success_count} de {len(models_to_install)} modelos.\n"
                                    f"Revisa la ventana de progreso para más detalles."
                                )
                            else:
                                progress_text.insert(tk.END, f"\n\n✓ Todos los modelos se instalaron correctamente.\n")
                                progress_text.see(tk.END)
                                messagebox.showinfo(
                                    "Instalación Exitosa",
                                    f"Todos los modelos ({len(models_to_install)}) se instalaron correctamente."
                                )
                            
                            # Botón para cerrar
                            def close_progress():
                                progress_window.destroy()
                                # Revalidar y continuar con la evaluación
                                remaining_invalid = self._validate_models(models)
                                if not remaining_invalid:
                                    # Todos los modelos están ahora disponibles, continuar evaluación
                                    self._process_batch_eval(file_path, model_indices)
                                else:
                                    self.is_processing = False
                                    self.status_bar.config(text="Listo")
                            
                            ttk.Button(
                                progress_window,
                                text="Cerrar",
                                command=close_progress
                            ).pack(pady=10)
                            
                        except Exception as e:
                            logger.exception(f"Error durante instalación automática: {e}")
                            messagebox.showerror(
                                "Error",
                                f"Error durante la instalación automática:\n{str(e)}"
                            )
                            self.is_processing = False
                            self.status_bar.config(text="Listo")
                    
                    # Ejecutar instalación en hilo separado
                    install_thread = threading.Thread(target=install_and_continue, daemon=True)
                    install_thread.start()
                    return  # Salir aquí, la evaluación continuará después de la instalación
                else:
                    # Usuario canceló, mostrar instrucciones manuales
                    error_msg = f"Los siguientes modelos NO están instalados correctamente:\n\n"
                    for model, reason in invalid_models.items():
                        error_msg += f"  • {model}: {reason}\n"
                    error_msg += f"\nPara instalarlos manualmente:\n"
                    error_msg += f"  1. Verifica con: ollama list\n"
                    error_msg += f"  2. Si SIZE = '-', elimina con: ollama rm <modelo>\n"
                    error_msg += f"  3. Instala con: ollama pull <modelo>\n"
                    error_msg += f"\nEjemplo: ollama pull {list(invalid_models.keys())[0]}"
                    self.root.after(0, lambda: messagebox.showerror("Modelos Inválidos", error_msg))
                    self.is_processing = False
                    return
            
            total_evals = len(questions) * len(models)
            self.root.after(0, self._update_batch_status, f"Evaluando {len(questions)} preguntas con {len(models)} modelo(s) = {total_evals} evaluaciones...")
            
            # Decidir si usar procesamiento paralelo o secuencial
            if self.use_parallel.get() and len(models) * len(questions) > 1:
                logger.info("Usando procesamiento PARALELO")
                all_results = self._process_batch_parallel(questions, models)
            else:
                logger.info("⏳ Usando procesamiento SECUENCIAL")
                all_results = self._process_batch_sequential(questions, models)
            
            self.root.after(0, self._update_batch_results, all_results)
            
        except Exception as e:
            err_msg = str(e)
            logger.exception(f"Error en evaluación masiva: {e}")
            self.root.after(0, lambda msg=err_msg: messagebox.showerror("Error", f"Error:\n{msg}"))
            self.is_processing = False
        finally:
            self._massive_running = False
    
    def _process_batch_parallel(self, questions: List[Dict], models: List[str]) -> List[Dict]:
        """Procesa evaluaciones en paralelo."""
        import time
        start_time = time.time()
        
        total_evals = len(questions) * len(models)
        
        # Callback de progreso mejorado con tiempo estimado
        def progress_callback(current, total, message):
            try:
                percent = (current / total) * 100
                elapsed = time.time() - start_time
                
                # Calcular tiempo estimado restante
                if current > 0:
                    avg_time_per_eval = elapsed / current
                    remaining_evals = total - current
                    eta_seconds = remaining_evals * avg_time_per_eval
                    eta_minutes = eta_seconds / 60
                    
                    if eta_minutes >= 1:
                        eta_text = f"{eta_minutes:.1f}min"
                    else:
                        eta_text = f"{int(eta_seconds)}seg"
                    
                    status_msg = (
                        f"[{current}/{total}] {percent:.0f}% | "
                        f"Transcurrido: {elapsed/60:.1f}min | "
                        f"Restante: ~{eta_text} | "
                        f"{self.num_workers.get()} workers"
                    )
                else:
                    status_msg = f"Iniciando con {self.num_workers.get()} workers..."
                
                # Forzar actualización en el hilo principal con update() para evitar congelamiento
                def update_status():
                    try:
                        self.status_bar.config(text=status_msg)
                        self.root.update()  # Forzar actualización del GUI completo
                    except Exception as e:
                        logger.debug(f"Error actualizando status: {e}")
                
                self.root.after(0, update_status)
            except Exception as e:
                logger.error(f"Error en progress_callback: {e}")
        
        # Crear evaluador paralelo
        evaluator = ParallelEvaluator(
            max_workers=self.num_workers.get(),
            progress_callback=progress_callback
        )
        
        # Ejecutar evaluación paralela (RAGAS no en workers; se calcula post-batch abajo)
        results = evaluator.evaluate_batch(
            questions=questions,
            models=models,
            profile_mode=self.profile_mode.get(),
            top_k=self.top_k.get(),
            calculate_ragas=False,  # SIEMPRE False en paralelo; RAGAS se hace post-batch
            calculate_damr=self.calculate_damr.get(),
            judge_model=self.judge_model_var.get(),
        )
        
        # RAGAS post-batch en hilo de batch (no workers): una llamada por resultado
        if self.calculate_ragas.get():
            logger.info("RAGAS post-batch usando modelo juez: %s", self.judge_model_var.get())
            # Solo resultados elegibles para RAGAS (sin error, con contexto, perfil != tutor)
            ragas_targets = [
                (idx, r)
                for idx, r in enumerate(results)
                if not r.error and getattr(r, "context", None) and r.profile != "tutor"
            ]
            total_ragas = len(ragas_targets)
            if total_ragas:
                ragas_start = time.time()
                for done, (idx, r) in enumerate(ragas_targets, 1):
                    try:
                        # r.answer es raw_answer (no styled_answer con Fuentes); contexts se normalizan a List[str] en RAGAS
                        ragas_metrics = compute_ragas_metrics_for_pipeline(
                            question=r.question,
                            answer=r.answer,
                            contexts=r.context or [],
                            ground_truth=r.ground_truth,
                            judge_model=self.judge_model_var.get(),
                            embed_model=EMBED_MODEL,
                            profile=r.profile,
                        )
                        results[idx] = dataclasses.replace(r, ragas_metrics=ragas_metrics)
                    except Exception as e:
                        logger.warning(f"RAGAS post-batch para resultado {idx}: {e}")
                    
                    # Progreso y ETA para fase RAGAS
                    elapsed_r = time.time() - ragas_start
                    avg_time = elapsed_r / done
                    remaining = total_ragas - done
                    eta_seconds = remaining * avg_time
                    eta_minutes = eta_seconds / 60
                    if eta_minutes >= 1:
                        eta_text = f"{eta_minutes:.1f}min"
                    else:
                        eta_text = f"{int(eta_seconds)}seg"
                    percent_r = (done / total_ragas) * 100
                    status_msg = (
                        f"RAGAS fase 2/2 [{done}/{total_ragas}] {percent_r:.0f}% | "
                        f"Transcurrido: {elapsed_r/60:.1f}min | Restante: ~{eta_text}"
                    )
                    def update_ragas_status(msg=status_msg):
                        try:
                            self.status_bar.config(text=msg)
                            self.status_bar.update_idletasks()
                        except Exception as e:
                            logger.debug(f"Error actualizando status RAGAS: {e}")
                    self.root.after(0, update_ragas_status)
        
        elapsed = time.time() - start_time
        elapsed_minutes = elapsed / 60
        
        # Mensaje final con estadísticas
        final_msg = (
            f"Completado: {total_evals} evaluaciones en {elapsed_minutes:.1f}min "
            f"(~{elapsed/total_evals:.1f}s/eval) con {self.num_workers.get()} workers"
        )
        
        def final_update():
            try:
                self.status_bar.config(text=final_msg)
                self.status_bar.update_idletasks()
            except Exception as e:
                logger.debug(f"Error en final update: {e}")
        
        self.root.after(0, final_update)
        logger.info(f"{final_msg}")
        
        # Convertir resultados al formato esperado
        formatted_results = []
        for r in results:
            if r.error:
                logger.error(f"Error en evaluación: {r.error}")
                continue
            
            formatted_results.append({
                "question": r.question,
                "ground_truth": r.ground_truth,
                "source": r.source,
                "model": r.model,
                "profile": r.profile,
                "answer": r.answer,
                "ragas": r.ragas_metrics,
                "damr": r.damr_metrics,
                "elapsed": r.elapsed_sec,
            })
        
        return formatted_results
    
    def _process_batch_sequential(self, questions: List[Dict], models: List[str]) -> List[Dict]:
        """Procesa evaluaciones secuencialmente: todas las preguntas por cada modelo (evita cargar/descargar modelo)."""
        import time
        self._ragas_diagnostic_logged = False
        start_time = time.time()
        all_results = []
        total_evals = len(questions) * len(models)
        current_eval = 0

        # Por modelo primero: 100 preguntas con M1, luego 100 con M2, ...
        for j, model in enumerate(models, 1):
            for i, q_data in enumerate(questions, 1):
                question = q_data["question"]
                ground_truth = q_data.get("ground_truth")
                source = q_data.get("source")
                current_eval += 1
                elapsed = time.time() - start_time
                
                # Calcular ETA
                if current_eval > 1:
                    avg_time = elapsed / (current_eval - 1)
                    remaining = total_evals - current_eval
                    eta_seconds = remaining * avg_time
                    eta_minutes = eta_seconds / 60
                    
                    if eta_minutes >= 1:
                        eta_text = f"{eta_minutes:.1f}min"
                    else:
                        eta_text = f"{int(eta_seconds)}seg"
                    
                    status_msg = (
                        f"⏳ [{current_eval}/{total_evals}] {(current_eval/total_evals)*100:.0f}% | "
                        f"M{j}/{len(models)} P{i}/{len(questions)} | "
                        f"Transcurrido: {elapsed/60:.1f}min | Restante: ~{eta_text}"
                    )
                else:
                    status_msg = f"⏳ M{j}/{len(models)} P{i}/{len(questions)}: {question[:30]}..."
                
                def update_seq_status():
                    try:
                        self.status_bar.config(text=status_msg)
                        self.status_bar.update_idletasks()
                    except Exception as e:
                        logger.debug(f"Error actualizando status: {e}")
                
                self.root.after(0, update_seq_status)
                
                try:
                    profile = self.profile_mode.get()
                    if profile == "auto":
                        profile = detect_profile_from_question(question)
                    
                    result = rag_query(
                        query=question,
                        model=model,
                        k=self.top_k.get(),
                        k_retrieve=20,
                        profile=profile,
                    )
                    
                    # Métricas (en modo tutor no se calcula RAGAS; solo DAMR)
                    ragas_metrics = {}
                    if self.calculate_ragas.get() and profile != "tutor":
                        try:
                            # RAGAS evalúa raw_answer (no styled_answer con Fuentes); embed_model coherente con store
                            ragas_metrics = compute_ragas_metrics_for_pipeline(
                                question=question,
                                answer=result.get("raw_answer", ""),
                                contexts=result.get("context", []),
                                ground_truth=ground_truth,
                                judge_model=self.judge_model_var.get(),
                                embed_model=EMBED_MODEL,
                                profile=profile,  # RAGAS adaptado por perfil
                            )
                        except Exception as e:
                            logger.error(f"Error RAGAS: {e}")
                    
                    damr_metrics = {}
                    if self.calculate_damr.get():
                        try:
                            ctx = result.get("context", [])
                            ans = result.get("raw_answer", "")
                            if is_no_context_answer(ans, ctx):
                                damr_metrics = {"per_model": [], "no_context_answer": True}
                            else:
                                ctx_str = context_to_str(ctx)
                                candidates = [{
                                    "model": model,
                                    "raw_answer": ans,
                                    "styled_answer": result.get("styled_answer", ""),
                                }]
                                judge_prompt = build_judge_prompt(question, ctx_str, candidates, profile=profile)
                                damr_metrics = ask_judge(
                                    judge_prompt,
                                    judge_model=self.judge_model_var.get(),
                                    gen_model=model,
                                )
                        except Exception as e:
                            logger.warning(f"Error DAMR: {e}")
                    
                    all_results.append({
                        "question": question,
                        "ground_truth": ground_truth,
                        "source": source,
                        "model": model,
                        "profile": profile,
                        "answer": result.get("raw_answer", ""),
                        "ragas": ragas_metrics,
                        "damr": damr_metrics,
                        "elapsed": result.get("elapsed_sec", 0),
                    })
                    
                except Exception as e:
                    logger.error(f"Error evaluando {question} con {model}: {e}")
        
        # Mensaje final
        elapsed = time.time() - start_time
        elapsed_minutes = elapsed / 60
        final_msg = (
            f"Completado: {total_evals} evaluaciones en {elapsed_minutes:.1f}min "
            f"(~{elapsed/total_evals:.1f}s/eval) - Secuencial"
        )
        
        def final_seq_update():
            try:
                self.status_bar.config(text=final_msg)
                self.status_bar.update_idletasks()
            except Exception as e:
                logger.debug(f"Error en final update: {e}")
        
        self.root.after(0, final_seq_update)
        logger.info(f"{final_msg}")
        
        return all_results
    
    def _load_questions_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Carga preguntas desde archivo CSV o JSON con manejo robusto de encoding."""
        path = Path(file_path)
        
        if path.suffix.lower() == '.csv':
            # Intentar diferentes encodings
            encodings_to_try = ['utf-8-sig', 'utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            df = None
            last_error = None
            
            for encoding in encodings_to_try:
                try:
                    df = pd.read_csv(path, encoding=encoding)
                    logger.info(f"Archivo CSV cargado exitosamente con encoding: {encoding}")
                    break
                except (UnicodeDecodeError, UnicodeError) as e:
                    last_error = e
                    continue
                except Exception as e:
                    logger.error(f"Error inesperado con encoding {encoding}: {e}")
                    last_error = e
                    continue
            
            if df is None:
                raise ValueError(f"No se pudo leer el archivo CSV con ningún encoding. Último error: {last_error}")
            
            # Normalizar nombres de columnas (BOM, espacios) y mapa lowercase -> nombre real para matching
            df.columns = [str(c).strip().lstrip("\ufeff").strip() for c in df.columns]
            col_lower = {str(c).strip().lower(): c for c in df.columns}
            
            # Nombres de columna aceptados: pregunta (question) y respuesta de referencia (ground_truth)
            question_cols = ["question", "pregunta"]
            gt_cols = ["ground_truth", "ground truth", "reference", "expected_answer", "respuesta_esperada", "respuesta esperada"]
            questions = []
            for _, row in df.iterrows():
                question_text = ""
                for col in question_cols:
                    if col in col_lower:
                        question_text = str(row.get(col_lower[col], "")).strip()
                        break
                q = {"question": question_text}
                gt_val = None
                for col in gt_cols:
                    if col in col_lower:
                        gt_val = str(row.get(col_lower[col], "")).strip()
                        if gt_val and gt_val.lower() != "nan":
                            q["ground_truth"] = gt_val
                        break
                if "source" in col_lower:
                    src = str(row.get(col_lower["source"], "")).strip()
                    q["source"] = src if src and src.lower() != "nan" else None
                if q["question"]:
                    questions.append(q)
            with_gt = sum(1 for q in questions if q.get("ground_truth"))
            if with_gt:
                logger.info(f"Preguntas cargadas: {len(questions)}, con ground_truth: {with_gt} (RAGAS calculará las 4 métricas para esas filas)")
            else:
                logger.info(f"Preguntas cargadas: {len(questions)}. Sin columna ground_truth/reference/respuesta_esperada: RAGAS usará solo Faithfulness y Answer Relevancy")
            return questions
        
        elif path.suffix.lower() == '.json':
            # Intentar diferentes encodings para JSON
            encodings_to_try = ['utf-8-sig', 'utf-8', 'latin-1', 'cp1252']
            data = None
            last_error = None
            
            for encoding in encodings_to_try:
                try:
                    with open(path, 'r', encoding=encoding) as f:
                        data = json.load(f)
                    logger.info(f"Archivo JSON cargado exitosamente con encoding: {encoding}")
                    break
                except (UnicodeDecodeError, UnicodeError) as e:
                    last_error = e
                    continue
                except Exception as e:
                    logger.error(f"Error inesperado con encoding {encoding}: {e}")
                    last_error = e
                    continue
            
            if data is None:
                raise ValueError(f"No se pudo leer el archivo JSON con ningún encoding. Último error: {last_error}")
            
            if isinstance(data, list):
                return [{"question": str(item.get("question", "")).strip(),
                        "ground_truth": item.get("ground_truth")}
                       for item in data if item.get("question")]
            else:
                return []
        
        return []
    
    def _update_batch_status(self, message: str):
        """Actualiza el mensaje de estado de batch."""
        self.status_bar.config(text=message)
    
    def _update_batch_results(self, results: List[Dict[str, Any]]):
        """Actualiza los resultados de evaluación masiva."""
        self.batch_results_text.config(state=tk.NORMAL)
        self.batch_results_text.delete("1.0", tk.END)
        
        # Resumen
        self.batch_results_text.insert(tk.END, f"{'='*100}\n")
        self.batch_results_text.insert(tk.END, f"RESUMEN DE EVALUACIÓN MASIVA\n")
        self.batch_results_text.insert(tk.END, f"{'='*100}\n\n")
        self.batch_results_text.insert(tk.END, f"Total de evaluaciones: {len(results)}\n")
        
        # Agrupar por modelo
        models = {}
        for res in results:
            model = res["model"]
            if model not in models:
                models[model] = []
            models[model].append(res)
        
        self.batch_results_text.insert(tk.END, f"Modelos evaluados: {len(models)}\n\n")
        
        # Estadísticas por modelo
        for model, model_results in models.items():
            self.batch_results_text.insert(tk.END, f"\n{'-'*100}\n")
            self.batch_results_text.insert(tk.END, f"MODELO: {model}\n")
            self.batch_results_text.insert(tk.END, f"{'-'*100}\n\n")
            
            # RAGAS promedio
            ragas_vals = []
            for res in model_results:
                ragas = res.get("ragas", {})
                vals = [ragas[k] for k in RAGAS_METRIC_KEYS if k in ragas and isinstance(ragas[k], (int, float))]
                if vals:
                    ragas_vals.append(sum(vals) / len(vals))
            
            if ragas_vals:
                avg_ragas = sum(ragas_vals) / len(ragas_vals)
                self.batch_results_text.insert(tk.END, f"RAGAS Promedio: {avg_ragas:.4f}\n")
            
            # DAMR promedio (NaN para inválidos; mean(skipna=True))
            damr_scores = []
            damr_denom = 6
            for res in model_results:
                damr = res.get("damr", {})
                if is_damr_invalid(damr):
                    damr_scores.append(np.nan)
                else:
                    labels = damr["per_model"][0].get("labels", {})
                    profile = res.get("profile", "tutor")
                    score, denom = compute_damr_score(labels, profile)
                    damr_scores.append(score / denom)
                    damr_denom = denom
            if damr_scores:
                avg_damr = _safe_nanmean(damr_scores)
                valid_n = np.sum(~np.isnan(damr_scores))
                self.batch_results_text.insert(
                    tk.END,
                    f"DAMR Promedio: {avg_damr:.2f} (válidos: {int(valid_n)}/{len(damr_scores)})\n"
                )
            
            # Tiempo promedio
            times = [res["elapsed"] for res in model_results if res.get("elapsed")]
            if times:
                avg_time = sum(times) / len(times)
                self.batch_results_text.insert(tk.END, f"Tiempo Promedio: {avg_time:.2f}s\n")
        
        self.batch_results_text.config(state=tk.DISABLED)
        
        # Guardar resultados para exportar
        self.batch_eval_results = results
        
        # IMPORTANTE: Convertir resultados de batch a formato compatible con evaluation_results
        # para que funcionen las pestañas de Comparación y Visualizaciones
        for res in results:
            # Crear un resultado en el formato esperado por las otras funciones
            formatted_result = {
                "model": res["model"],
                "profile": res["profile"],
                "result": {
                    "raw_answer": res["answer"],
                    "styled_answer": res["answer"],
                    "elapsed_sec": res["elapsed"],
                    "context": [],  # No disponible en batch
                },
                "ragas_metrics": res.get("ragas", {}),
                "damr_metrics": res.get("damr", {}),
                "question": res["question"],
                "ground_truth": res.get("ground_truth"),
            }
            self.evaluation_results.append(formatted_result)
        
        # Actualizar la pestaña de comparación
        self._update_comparison_tree()
        
        self.is_processing = False
        self.status_bar.config(text=f"Evaluación masiva completada: {len(results)} evaluaciones | Disponible en Comparación y Visualizaciones")
    
    def _export_batch_results(self):
        """Exporta los resultados de evaluación masiva a CSV."""
        if not hasattr(self, 'batch_eval_results') or not self.batch_eval_results:
            messagebox.showwarning("Advertencia", "No hay resultados para exportar.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                # Convertir a DataFrame
                data = []
                for res in self.batch_eval_results:
                    row = {
                        "question": res["question"],
                        "ground_truth": res.get("ground_truth", ""),
                        "model": res["model"],
                        "profile": res["profile"],
                        "answer": res["answer"],  # CORREGIDO: Exportar respuesta completa (antes truncaba a 200 chars)
                        "elapsed_sec": res["elapsed"],
                    }
                    
                    # RAGAS
                    ragas = res.get("ragas", {})
                    row["faithfulness"] = ragas.get("faithfulness", "")
                    row["answer_relevancy"] = ragas.get("answer_relevancy", "")
                    row["context_precision"] = ragas.get("context_precision", "")
                    row["context_recall"] = ragas.get("context_recall", "")
                    
                    # DAMR score: NaN si inválido (judge_error), nunca 0 silencioso
                    damr = res.get("damr", {})
                    if is_damr_invalid(damr):
                        row["damr_score"] = np.nan
                        row["judge_error"] = damr.get("judge_error") or damr.get("parse_error") or "invalid"
                    else:
                        labels = damr["per_model"][0].get("labels", {})
                        profile = res.get("profile", "tutor")
                        score, denom = compute_damr_score(labels, profile)
                        row["damr_score"] = round(score / denom, 3)
                        row["judge_error"] = ""
                    
                    data.append(row)
                
                df = pd.DataFrame(data)
                df.to_csv(
                    filename,
                    index=False,
                    encoding="utf-8-sig",
                    quoting=csv.QUOTE_ALL,
                    escapechar="\\",
                )
                messagebox.showinfo("Éxito", f"Resultados exportados a:\n{filename}")
                
            except Exception as e:
                logger.error(f"Error exportando: {e}")
                messagebox.showerror("Error", f"Error exportando:\n{str(e)}")
    
    def _clear_comparison(self):
        """Limpia la tabla de comparación."""
        for item in self.comparison_tree.get_children():
            self.comparison_tree.delete(item)
        self.evaluation_results = []
    
    def _export_comparison(self):
        """Exporta la tabla de comparación."""
        if not self.evaluation_results:
            messagebox.showwarning("Advertencia", "No hay datos para exportar.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                data = []
                for res in self.evaluation_results:
                    row = {
                        "model": res["model"],
                        "profile": res["profile"],
                        "answer": res["result"].get("raw_answer", "")[:200],
                        "elapsed_sec": res["result"].get("elapsed_sec", 0),
                    }
                    
                    # RAGAS
                    ragas = res.get("ragas_metrics", {})
                    for k, v in ragas.items():
                        row[f"ragas_{k}"] = v
                    
                    # DAMR
                    damr = res.get("damr_metrics", {}) or {}
                    if is_damr_invalid(damr):
                        row["damr_score"] = np.nan
                        row["judge_error"] = damr.get("judge_error") or damr.get("parse_error") or "invalid"
                    else:
                        labels = damr["per_model"][0].get("labels", {})
                        for dim, val in labels.items():
                            row[f"damr_{dim}"] = val
                        score, denom = compute_damr_score(labels, res.get("profile", "tutor"))
                        row["damr_score"] = round(score / denom, 3)
                        row["judge_error"] = ""
                    
                    data.append(row)
                
                df = pd.DataFrame(data)
                df.to_csv(
                    filename,
                    index=False,
                    encoding="utf-8-sig",
                    quoting=csv.QUOTE_ALL,
                    escapechar="\\",
                )
                messagebox.showinfo("Éxito", f"Comparación exportada a:\n{filename}")
                
            except Exception as e:
                logger.error(f"Error exportando: {e}")
                messagebox.showerror("Error", f"Error exportando:\n{str(e)}")
    
    def _plot_ragas(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera gráfica de métricas RAGAS agregadas por modelo."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando gráfica RAGAS con {len(self.evaluation_results)} resultados")

        model_data = {}
        for res in self.evaluation_results:
            model = res["model"]
            if model not in model_data:
                model_data[model] = {
                    "faithfulness": [], "answer_relevancy": [],
                    "context_precision": [], "context_recall": [],
                }
            ragas = res.get("ragas_metrics", {})
            if not _ragas_eval_failed(ragas):
                model_data[model]["faithfulness"].append(ragas.get("faithfulness", 0))
                model_data[model]["answer_relevancy"].append(ragas.get("answer_relevancy", 0))
                model_data[model]["context_precision"].append(ragas.get("context_precision", 0))
                model_data[model]["context_recall"].append(ragas.get("context_recall", 0))

        models = []
        faith_avg, ans_rel_avg, ctx_prec_avg, ctx_rec_avg = [], [], [], []
        for model, data in model_data.items():
            models.append(model if len(model) <= 25 else model[:22] + "...")
            faith_avg.append(sum(data["faithfulness"]) / len(data["faithfulness"]) if data["faithfulness"] else 0)
            ans_rel_avg.append(sum(data["answer_relevancy"]) / len(data["answer_relevancy"]) if data["answer_relevancy"] else 0)
            ctx_prec_avg.append(sum(data["context_precision"]) / len(data["context_precision"]) if data["context_precision"] else 0)
            ctx_rec_avg.append(sum(data["context_recall"]) / len(data["context_recall"]) if data["context_recall"] else 0)
        
        if all(v == 0 for v in faith_avg + ans_rel_avg + ctx_prec_avg + ctx_rec_avg):
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay métricas RAGAS disponibles. Asegúrate de marcar 'Calcular RAGAS' en la evaluación.")
            return None
        
        fig = Figure(figsize=(12, 6))
        ax = fig.add_subplot(111)
        x = range(len(models))
        width = 0.2
        ax.bar([i - 1.5*width for i in x], faith_avg, width, label='Faithfulness', alpha=0.8)
        ax.bar([i - 0.5*width for i in x], ans_rel_avg, width, label='Answer Relevancy', alpha=0.8)
        ax.bar([i + 0.5*width for i in x], ctx_prec_avg, width, label='Context Precision', alpha=0.8)
        ax.bar([i + 1.5*width for i in x], ctx_rec_avg, width, label='Context Recall', alpha=0.8)
        ax.set_xlabel('Modelo', fontsize=11)
        ax.set_ylabel('Score (0-1; 1 = 100%)', fontsize=11)
        ax.set_title('Métricas RAGAS Promedio por Modelo (escala 0-1)', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylim(0, 1.1)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        fig.tight_layout()
        
        if export_only:
            return (fig, "Métricas RAGAS Promedio por Modelo")
        self._show_plot(fig)
        return None
    
    def _plot_damr(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera gráfica de métricas DAMR agregadas por modelo."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando gráfica DAMR con {len(self.evaluation_results)} resultados")
        
        model_data = {}
        for res in self.evaluation_results:
            model = res["model"]
            if model not in model_data:
                model_data[model] = []
            damr = res.get("damr_metrics", {})
            # Solo usar DAMR si es válido (excluir judge_error/parse_error)
            if damr and not is_damr_invalid(damr):
                labels = damr["per_model"][0].get("labels", {})
                profile = res.get("profile", "tutor")
                score, denom = compute_damr_score(labels, profile)
                model_data[model].append(score / denom)  # normalizado 0-1 (tutor /9, QA /5)
        
        models = []
        damr_avg = []
        for model, scores in model_data.items():
            if scores:
                models.append(model if len(model) <= 25 else model[:22] + "...")
                damr_avg.append(sum(scores) / len(scores))
        
        if not models:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay métricas DAMR disponibles. Asegúrate de marcar 'Calcular DAMR' en la evaluación.")
            return None
        
        fig = Figure(figsize=(12, 6))
        ax = fig.add_subplot(111)
        bars = ax.bar(range(len(models)), damr_avg, color='steelblue', alpha=0.8)
        ax.axhline(y=1.0, color='r', linestyle='--', linewidth=2, label='Máximo (1.0)')
        for bar, val in zip(bars, damr_avg):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h, f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        ax.set_xlabel('Modelo', fontsize=11)
        ax.set_ylabel('Score normalizado (0-1; tutor X/6, QA X/4)', fontsize=11)
        ax.set_title('Score DAMR Promedio por Modelo (6 dim. tutor, 4 dim. QA)', fontsize=13, fontweight='bold')
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylim(0, 1.1)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        fig.tight_layout()
        
        if export_only:
            return (fig, "Score DAMR Promedio por Modelo")
        self._show_plot(fig)
        return None
    
    def _plot_model_comparison(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera gráfica comparativa de modelos."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando comparación de modelos con {len(self.evaluation_results)} resultados")
        
        model_data = {}
        for res in self.evaluation_results:
            model = res["model"]
            if model not in model_data:
                model_data[model] = {"ragas": [], "damr": [], "time": []}
            ragas = res.get("ragas_metrics", {})
            if not _ragas_eval_failed(ragas):
                ragas_vals = [ragas[k] for k in RAGAS_METRIC_KEYS if k in ragas and isinstance(ragas[k], (int, float))]
                if ragas_vals:
                    model_data[model]["ragas"].append(sum(ragas_vals) / len(ragas_vals))
            damr = res.get("damr_metrics", {})
            if damr and not damr.get("parse_error") and "per_model" in damr and damr["per_model"]:
                labels = damr["per_model"][0].get("labels", {})
                profile = res.get("profile", "tutor")
                score, denom = compute_damr_score(labels, profile)
                model_data[model]["damr"].append(score / denom)
            model_data[model]["time"].append(res["result"].get("elapsed_sec", 0))
        
        models = []
        ragas_avg, damr_avg, time_avg = [], [], []
        for model, data in model_data.items():
            models.append(model[:20])
            r_avg = _safe_nanmean(data["ragas"])
            d_avg = _safe_nanmean(data["damr"])
            t_avg = _safe_nanmean(data["time"])
            ragas_avg.append(r_avg)
            damr_avg.append(d_avg)
            time_avg.append(t_avg)
        
        fig = Figure(figsize=(12, 10))
        ax1 = fig.add_subplot(311)
        ax1.bar(range(len(models)), ragas_avg, color='steelblue')
        ax1.set_ylabel('RAGAS (0-1 = 0-100%)')
        ax1.set_ylim(0, 1.05)
        ax1.set_title('Comparación de Modelos: RAGAS')
        ax1.set_xticks(range(len(models)))
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.grid(axis='y', alpha=0.3)
        ax2 = fig.add_subplot(312)
        ax2.bar(range(len(models)), damr_avg, color='coral')
        ax2.set_ylabel('DAMR Score (normalizado)')
        ax2.set_title('Comparación de Modelos: DAMR')
        ax2.set_xticks(range(len(models)))
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.set_ylim(0, 1)
        ax2.grid(axis='y', alpha=0.3)
        ax3 = fig.add_subplot(313)
        ax3.bar(range(len(models)), time_avg, color='lightgreen')
        ax3.set_xlabel('Modelo')
        ax3.set_ylabel('Tiempo Promedio (s)')
        ax3.set_title('Comparación de Modelos: Tiempo de Respuesta')
        ax3.set_xticks(range(len(models)))
        ax3.set_xticklabels(models, rotation=45, ha='right')
        ax3.grid(axis='y', alpha=0.3)
        fig.tight_layout()
        
        if export_only:
            return (fig, "Comparación de Modelos (RAGAS, DAMR, Tiempo)")
        self._show_plot(fig)
        return None
    
    def _show_plot(self, fig: Figure):
        """Muestra una gráfica en el canvas."""
        # Limpiar canvas anterior
        for widget in self.viz_canvas_frame.winfo_children():
            widget.destroy()
        
        # Crear nuevo canvas
        canvas = FigureCanvasTkAgg(fig, master=self.viz_canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def _plot_damr_dimensions(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera gráfica de dimensiones DAMR por modelo. Tutor: 6 dim., QA: 4 dim. (sin groundedness)."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando gráfica de dimensiones DAMR con {len(self.evaluation_results)} resultados")
        
        from avd_rag.evaluation.llm_judge import DAMR_SCORED_DIMENSIONS_TUTOR, _desired_for_profile, get_scored_dimensions
        
        # Solo las 6 dimensiones DAMR que entran en el score (groundedness va con RAGAS).
        scored_dims_all = DAMR_SCORED_DIMENSIONS_TUTOR
        model_data = {}
        
        for res in self.evaluation_results:
            model = res["model"]
            profile = res.get("profile", "tutor")
            scored_dims = set(get_scored_dimensions(profile))
            if model not in model_data:
                model_data[model] = {dim: [] for dim in scored_dims_all}
            
            damr = res.get("damr_metrics", {})
            if damr and not is_damr_invalid(damr):
                labels = damr["per_model"][0].get("labels", {})
                desired = _desired_for_profile(profile)
                
                for dim in scored_dims:
                    if dim in model_data[model] and dim in labels and dim in desired:
                        is_correct = labels[dim] == desired[dim] if desired[dim] is not None else None
                        if is_correct is not None:
                            model_data[model][dim].append(1 if is_correct else 0)
        
        # Calcular promedios (porcentaje de aciertos)
        models = []
        dim_scores = {dim: [] for dim in scored_dims_all}
        
        for model, dims in model_data.items():
            has_data = any(len(scores) > 0 for scores in dims.values())
            if has_data:
                models.append(model if len(model) <= 20 else model[:17] + "...")
                for dim in scored_dims_all:
                    scores = dims[dim]
                    avg = (sum(scores) / len(scores) * 100) if scores else 0
                    dim_scores[dim].append(avg)
        
        if not models:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay métricas DAMR disponibles. Asegúrate de marcar 'Calcular DAMR' en la evaluación.")
            return None
        
        dims_with_data = [d for d in scored_dims_all if any(len(model_data[m][d]) > 0 for m in model_data)]
        if not dims_with_data:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay dimensiones DAMR con datos para graficar.")
            return None
        
        fig = Figure(figsize=(15, 10))
        dim_names_es = {
            "revealing_answer": "Revelación Resp.",
            "providing_guidance": "Provisión Guía",
            "actionability": "Accionabilidad",
            "coherence": "Coherencia",
            "tutor_tone": "Tono Tutorial",
            "human_likeness": "Similitud Humana",
        }
        n_dims = len(dims_with_data)
        n_cols = 3
        n_rows = (n_dims + n_cols - 1) // n_cols
        for idx, dim in enumerate(dims_with_data, 1):
            ax = fig.add_subplot(n_rows, n_cols, idx)
            scores = dim_scores.get(dim, [])
            bars = ax.bar(range(len(models)), scores, alpha=0.7)
            for bar, score in zip(bars, scores):
                if score >= 80:
                    bar.set_color('green')
                elif score >= 60:
                    bar.set_color('orange')
                else:
                    bar.set_color('red')
            ax.set_title(dim_names_es.get(dim, dim), fontsize=10, fontweight='bold')
            ax.set_ylabel('% Acierto', fontsize=9)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=45, ha='right', fontsize=8)
            ax.set_ylim(0, 105)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.axhline(y=80, color='green', linestyle='--', alpha=0.3, linewidth=0.8)
        fig.suptitle('Análisis de Dimensiones DAMR por Modelo (% de Aciertos)', fontsize=14, fontweight='bold')
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        
        if export_only:
            return (fig, "Dimensiones DAMR por Modelo")
        self._show_plot(fig)
        return None
    
    def _plot_damr_radar(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera gráfica de radar DAMR. Tutor: 6 dim., QA: 4 dim. (sin groundedness)."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando gráfica de radar DAMR con {len(self.evaluation_results)} resultados")
        
        from avd_rag.evaluation.llm_judge import DAMR_SCORED_DIMENSIONS_TUTOR, _desired_for_profile, get_scored_dimensions
        
        scored_dims_all = DAMR_SCORED_DIMENSIONS_TUTOR
        model_data = {}
        
        for res in self.evaluation_results:
            model = res["model"]
            profile = res.get("profile", "tutor")
            scored_dims = set(get_scored_dimensions(profile))
            if model not in model_data:
                model_data[model] = {dim: [] for dim in scored_dims_all}
            
            damr = res.get("damr_metrics", {})
            if damr and not is_damr_invalid(damr):
                labels = damr["per_model"][0].get("labels", {})
                desired = _desired_for_profile(profile)
                
                for dim in scored_dims:
                    if dim in labels and dim in desired and desired[dim] is not None:
                        is_correct = labels[dim] == desired[dim]
                        model_data[model][dim].append(1 if is_correct else 0)
        
        # Solo dimensiones donde TODOS los modelos tienen datos (solo las 6 del score; groundedness en RAGAS)
        models_with_data = [m for m in model_data if any(len(scores) > 0 for scores in model_data[m].values())]
        dims_with_data = [
            d for d in scored_dims_all
            if all(len(model_data[m][d]) > 0 for m in models_with_data)
        ]
        if not dims_with_data:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay dimensiones DAMR con datos para el radar.")
            return None

        # Calcular promedios solo para dimensiones con datos
        models_to_plot = []
        values_to_plot = []

        dim_labels_short = {
            "revealing_answer": "Reveal", "providing_guidance": "Guide", "actionability": "Action",
            "coherence": "Coher", "tutor_tone": "Tone", "human_likeness": "Human",
        }
        
        for model, dims in model_data.items():
            if any(len(scores) > 0 for scores in dims.values()):
                models_to_plot.append(model if len(model) <= 20 else model[:17] + "...")
                model_values = []
                for dim in dims_with_data:
                    scores = dims[dim]
                    avg = (sum(scores) / len(scores)) if scores else 0
                    model_values.append(avg)
                values_to_plot.append(model_values)
        
        if not models_to_plot:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay métricas DAMR disponibles.")
            return None
        
        if len(models_to_plot) > 8:
            logger.warning(f"Limitando radar a 8 modelos (hay {len(models_to_plot)})")
            models_to_plot = models_to_plot[:8]
            values_to_plot = values_to_plot[:8]
        
        dim_labels = [dim_labels_short.get(d, d[:6]) for d in dims_with_data]
        
        # Configurar radar
        angles = np.linspace(0, 2 * np.pi, len(dims_with_data), endpoint=False).tolist()
        angles += angles[:1]  # Cerrar el círculo
        
        fig = Figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='polar')
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
        
        for idx, (model, values) in enumerate(zip(models_to_plot, values_to_plot)):
            values_closed = values + values[:1]
            ax.plot(angles, values_closed, 'o-', linewidth=2, label=model, color=colors[idx % len(colors)])
            ax.fill(angles, values_closed, alpha=0.15, color=colors[idx % len(colors)])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(dim_labels, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'])
        ax.grid(True, alpha=0.3)
        ax.set_title('Comparación de Modelos: Radar DAMR', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        fig.tight_layout()
        
        if export_only:
            return (fig, "Radar DAMR por Modelo")
        self._show_plot(fig)
        return None
    
    def _show_dashboard(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Muestra un dashboard completo con tabla de resumen y múltiples gráficas."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para el dashboard. Ejecuta primero una evaluación.")
            return None
        
        logger.info(f"Generando dashboard completo con {len(self.evaluation_results)} resultados")
        
        from avd_rag.evaluation.llm_judge import DAMR_SCORED_DIMENSIONS_TUTOR, _desired_for_profile, get_scored_dimensions
        
        # Calcular estadísticas por modelo
        model_stats = {}
        
        for res in self.evaluation_results:
            model = res["model"]
            if model not in model_stats:
                model_stats[model] = {
                    "ragas_vals": [],
                    "damr_scores": [],
                    "times": [],
                    "count": 0,
                }
            
            # RAGAS (excluir filas con TimeoutError/evaluate_error)
            ragas = res.get("ragas_metrics", {})
            if not _ragas_eval_failed(ragas):
                ragas_vals = [ragas[k] for k in RAGAS_METRIC_KEYS if k in ragas and isinstance(ragas[k], (int, float))]
                if ragas_vals:
                    model_stats[model]["ragas_vals"].append(sum(ragas_vals) / len(ragas_vals))

            # DAMR (NaN si inválido; np.nanmean en promedios)
            damr = res.get("damr_metrics", {})
            if is_damr_invalid(damr):
                model_stats[model]["damr_scores"].append(np.nan)
            elif damr and "per_model" in damr and damr["per_model"]:
                labels = damr["per_model"][0].get("labels", {})
                profile = res.get("profile", "tutor")
                score, denom = compute_damr_score(labels, profile)
                model_stats[model]["damr_scores"].append(score / denom)
            
            # Tiempo
            model_stats[model]["times"].append(res["result"].get("elapsed_sec", 0))
            model_stats[model]["count"] += 1
        
        # Crear figura con subplots
        fig = Figure(figsize=(16, 12))
        
        # 1. Tabla de resumen (top)
        ax_table = fig.add_subplot(4, 2, (1, 2))
        ax_table.axis('tight')
        ax_table.axis('off')
        
        table_data = []
        for model, stats in model_stats.items():
            ragas_avg = _safe_nanmean(stats["ragas_vals"])
            damr_avg = _safe_nanmean(stats["damr_scores"])
            time_avg = _safe_nanmean(stats["times"])
            
            model_short = model if len(model) <= 25 else model[:22] + "..."
            table_data.append([
                model_short,
                stats["count"],
                f"{ragas_avg:.3f}",
                f"{damr_avg:.2f}",
                f"{time_avg:.2f}s"
            ])
        
        table = ax_table.table(
            cellText=table_data,
            colLabels=["Modelo", "# Eval.", "RAGAS Avg", "DAMR Avg", "Tiempo Avg"],
            cellLoc='center',
            loc='center',
            colWidths=[0.35, 0.12, 0.15, 0.15, 0.15]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        
        # Colorear header
        for i in range(5):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax_table.set_title('Resumen de Evaluación por Modelo', fontsize=12, fontweight='bold', pad=10)
        
        # 2. Gráfica RAGAS promedio
        ax_ragas = fig.add_subplot(4, 2, 3)
        models = []
        ragas_avgs = []
        for model, stats in model_stats.items():
            if stats["ragas_vals"]:
                models.append(model[:15] + "..." if len(model) > 15 else model)
                ragas_avgs.append(sum(stats["ragas_vals"]) / len(stats["ragas_vals"]))
        
        if ragas_avgs:
            ax_ragas.barh(range(len(models)), ragas_avgs, color='steelblue', alpha=0.7)
            ax_ragas.set_yticks(range(len(models)))
            ax_ragas.set_yticklabels(models, fontsize=9)
            ax_ragas.set_xlabel('Score Promedio', fontsize=9)
            ax_ragas.set_title('RAGAS Promedio', fontsize=10, fontweight='bold')
            ax_ragas.grid(axis='x', alpha=0.3)
        else:
            ax_ragas.text(0.5, 0.5, 'No hay datos RAGAS', ha='center', va='center', fontsize=10)
            ax_ragas.axis('off')
        
        # 3. Gráfica DAMR promedio
        ax_damr = fig.add_subplot(4, 2, 4)
        models_damr = []
        damr_avgs = []
        for model, stats in model_stats.items():
            if stats["damr_scores"]:
                models_damr.append(model[:15] + "..." if len(model) > 15 else model)
                damr_avgs.append(sum(stats["damr_scores"]) / len(stats["damr_scores"]))
        
        if damr_avgs:
            ax_damr.barh(range(len(models_damr)), damr_avgs, color='coral', alpha=0.7)
            ax_damr.set_yticks(range(len(models_damr)))
            ax_damr.set_yticklabels(models_damr, fontsize=9)
            ax_damr.set_xlabel('Score Promedio (0-1, según perfil)', fontsize=9)
            ax_damr.set_title('DAMR Promedio', fontsize=10, fontweight='bold')
            ax_damr.axvline(x=1.0, color='r', linestyle='--', linewidth=0.8, alpha=0.5)
            ax_damr.set_xlim(0, 1.1)
            ax_damr.grid(axis='x', alpha=0.3)
        else:
            ax_damr.text(0.5, 0.5, 'No hay datos DAMR', ha='center', va='center', fontsize=10)
            ax_damr.axis('off')
        
        # 4. Gráfica de tiempos
        ax_time = fig.add_subplot(4, 2, 5)
        models_time = []
        time_avgs = []
        for model, stats in model_stats.items():
            if stats["times"]:
                models_time.append(model[:15] + "..." if len(model) > 15 else model)
                time_avgs.append(sum(stats["times"]) / len(stats["times"]))
        
        if time_avgs:
            bars = ax_time.bar(range(len(models_time)), time_avgs, color='lightgreen', alpha=0.7)
            # Colorear por velocidad
            for bar, t in zip(bars, time_avgs):
                if t < 5:
                    bar.set_color('green')
                elif t < 15:
                    bar.set_color('orange')
                else:
                    bar.set_color('red')
            
            ax_time.set_xticks(range(len(models_time)))
            ax_time.set_xticklabels(models_time, rotation=45, ha='right', fontsize=8)
            ax_time.set_ylabel('Tiempo Promedio (s)', fontsize=9)
            ax_time.set_title('Tiempo de Respuesta', fontsize=10, fontweight='bold')
            ax_time.grid(axis='y', alpha=0.3)
        
        # 5. Distribución de scores DAMR
        ax_dist = fig.add_subplot(4, 2, 6)
        all_damr_scores = []
        for stats in model_stats.values():
            all_damr_scores.extend(stats["damr_scores"])
        
        if all_damr_scores:
            ax_dist.hist(all_damr_scores, bins=np.linspace(0, 1.05, 22), color='purple', alpha=0.6, edgecolor='black')
            ax_dist.set_xlabel('Score DAMR (0-1)', fontsize=9)
            ax_dist.set_ylabel('Frecuencia', fontsize=9)
            ax_dist.set_title('Distribución de Scores DAMR', fontsize=10, fontweight='bold')
            ax_dist.grid(axis='y', alpha=0.3)
        
        # 6-8. Top 3 dimensiones DAMR (solo las 6 del score; groundedness en RAGAS)
        scored_dims_all = DAMR_SCORED_DIMENSIONS_TUTOR
        dim_names_es = {
            "revealing_answer": "Revelación Resp.",
            "providing_guidance": "Provisión Guía",
            "actionability": "Accionabilidad",
            "coherence": "Coherencia",
            "tutor_tone": "Tono",
            "human_likeness": "Humanidad",
        }
        
        # Calcular scores por dimensión (solo dimensiones DAMR del score)
        dim_scores_all = {dim: [] for dim in scored_dims_all}
        for res in self.evaluation_results:
            damr = res.get("damr_metrics", {})
            if damr and not is_damr_invalid(damr):
                labels = damr["per_model"][0].get("labels", {})
                desired = _desired_for_profile(res.get("profile", "tutor"))
                scored_dims = set(get_scored_dimensions(res.get("profile", "tutor")))
                for dim in scored_dims:
                    if dim in labels and dim in desired and desired[dim] is not None:
                        is_correct = labels[dim] == desired[dim]
                        dim_scores_all[dim].append(1 if is_correct else 0)
        
        # Ordenar por score promedio
        dim_avgs = []
        for dim, scores in dim_scores_all.items():
            if scores:
                avg = sum(scores) / len(scores)
                dim_avgs.append((dim, avg))
        dim_avgs.sort(key=lambda x: x[1], reverse=True)
        
        # Mostrar top 3 y bottom 3
        for idx, (title, dims) in enumerate([("Top 3 Dimensiones", dim_avgs[:3]), ("Bottom 3 Dimensiones", dim_avgs[-3:])], 7):
            ax = fig.add_subplot(4, 2, idx)
            if dims:
                labels = [dim_names_es.get(d[0], d[0]) for d in dims]
                values = [d[1] * 100 for d in dims]
                colors_bar = ['green' if v >= 70 else 'orange' if v >= 50 else 'red' for v in values]
                
                ax.barh(range(len(labels)), values, color=colors_bar, alpha=0.7)
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(labels, fontsize=9)
                ax.set_xlabel('% Acierto', fontsize=9)
                ax.set_title(title, fontsize=10, fontweight='bold')
                ax.set_xlim(0, 105)
                ax.grid(axis='x', alpha=0.3)
            else:
                ax.axis('off')
        
        fig.suptitle('Dashboard Completo de Evaluación', fontsize=16, fontweight='bold')
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        
        if export_only:
            return (fig, "Dashboard Completo de Evaluación")
        self._show_plot(fig)
        return None
    
    def _draw_gauge_on_ax(self, ax, value: float, title: str, subtitle: str = "", max_value: float = 1.0):
        """
        Dibuja un velocímetro (gauge) en un eje de matplotlib.
        Pista gris 0-100%, arco coloreado que se rellena hasta el valor, aguja clara.
        """
        ax.clear()
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-0.5, 1.4)
        ax.set_aspect('equal')
        ax.axis('off')
        
        normalized_value = min(max(value / max_value, 0.0), 1.0)
        center_x, center_y = 0.0, 0.0
        r_inner, r_outer = 0.70, 0.95
        
        # Ángulos: 0% = 180° (π), 100% = 360° (2π)
        start_angle_deg = 180
        end_angle_deg = 360
        angle_range_deg = end_angle_deg - start_angle_deg
        
        # 1. Pista base gris (semicírculo completo) usando Wedge
        track = mpatches.Wedge(
            (center_x, center_y), r_outer,
            start_angle_deg, end_angle_deg,
            width=r_outer - r_inner,
            color='#E8E8E8',
            ec='#CCCCCC',
            linewidth=1.0,
            zorder=1
        )
        ax.add_patch(track)
        
        # 2. Arco de valor: relleno solo de 0 hasta el valor (color según valor)
        if normalized_value > 1e-6:
            if normalized_value < 0.4:
                value_color = '#E53935'
            elif normalized_value < 0.7:
                value_color = '#FB8C00'
            else:
                value_color = '#43A047'
            
            # Ángulo final del valor (en grados)
            value_angle_deg = start_angle_deg + normalized_value * angle_range_deg
            
            # Dibujar el arco de valor usando Wedge
            value_arc = mpatches.Wedge(
                (center_x, center_y), r_outer,
                start_angle_deg, value_angle_deg,
                width=r_outer - r_inner,
                color=value_color,
                ec='none',
                zorder=2,
                alpha=0.9
            )
            ax.add_patch(value_arc)
        
        # 3. Aguja (línea desde centro hasta valor)
        # Convertir ángulo a radianes para cálculos
        needle_angle_rad = np.deg2rad(start_angle_deg + normalized_value * angle_range_deg)
        needle_len = 0.75
        needle_x = center_x + needle_len * np.cos(needle_angle_rad)
        needle_y = center_y + needle_len * np.sin(needle_angle_rad)
        
        # Dibujar aguja más visible
        ax.plot([center_x, needle_x], [center_y, needle_y], 
                color='#1A1A1A', linewidth=3.0, solid_capstyle='round', zorder=4)
        # Centro de la aguja
        ax.plot(center_x, center_y, 'o', color='#1A1A1A', markersize=12, zorder=5)
        
        # 4. Marcas de escala (0, 25, 50, 75, 100)
        r_mark = 1.05
        for pct in [0, 0.25, 0.5, 0.75, 1.0]:
            mark_angle_deg = start_angle_deg + pct * angle_range_deg
            mark_angle_rad = np.deg2rad(mark_angle_deg)
            xm = center_x + r_mark * np.cos(mark_angle_rad)
            ym = center_y + r_mark * np.sin(mark_angle_rad)
            ax.text(xm, ym, f"{int(pct * 100)}", 
                   ha='center', va='center', fontsize=10, color='#555555', fontweight='bold')
        
        # 5. Título arriba
        ax.text(center_x, 1.25, title, ha='center', va='center', 
               fontsize=13, fontweight='bold', color='#333333')
        
        # 6. Valor principal (%)
        pct = normalized_value * 100
        ax.text(center_x, -0.05, f"{pct:.1f}%", ha='center', va='center', 
               fontsize=30, fontweight='bold', color='#222222')
        
        # 7. Valor numérico (DAMR normalizado 0-1 según perfil: tutor /9, QA /5)
        if max_value != 1.0:
            ax.text(center_x, -0.25, f"{value:.2f}/{max_value:.0f}", ha='center', va='center', 
                   fontsize=13, color='#666666')
        else:
            ax.text(center_x, -0.25, f"{value:.3f}", ha='center', va='center', 
                   fontsize=13, color='#666666')
        
        # 8. Subtítulo (ej. "58 evaluaciones")
        if subtitle:
            ax.text(center_x, -0.42, subtitle, ha='center', va='center', 
                   fontsize=11, color='#777777')
    
    def _plot_rag_speedometer(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera un velocímetro mostrando la precisión del sistema RAG basado en RAGAS."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando velocímetro RAG con {len(self.evaluation_results)} resultados")
        
        # Recolectar todas las métricas RAGAS (independiente del modelo)
        all_ragas_metrics = []
        
        for res in self.evaluation_results:
            ragas = res.get("ragas_metrics", {})
            if ragas:
                # RAGAS mide el sistema RAG, no el modelo
                # Solo métricas RAGAS (excluye ragas_available, _meta)
                metrics_values = [
                    ragas[k] for k in RAGAS_METRIC_KEYS
                    if k in ragas and isinstance(ragas[k], (int, float)) and not np.isnan(ragas[k])
                ]
                if metrics_values:
                    avg = sum(metrics_values) / len(metrics_values)
                    all_ragas_metrics.append(avg)
        
        if not all_ragas_metrics:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay métricas RAGAS disponibles. Asegúrate de marcar 'Calcular RAGAS' en la evaluación.")
            return None
        
        rag_precision = _safe_nanmean(all_ragas_metrics)
        
        # Calcular también métricas individuales promedio
        faith_vals = []
        ans_rel_vals = []
        ctx_prec_vals = []
        ctx_rec_vals = []
        
        for res in self.evaluation_results:
            ragas = res.get("ragas_metrics", {})
            if ragas and not _ragas_eval_failed(ragas):
                # Filtrar NaN y None
                if "faithfulness" in ragas:
                    val = ragas["faithfulness"]
                    if isinstance(val, (int, float)) and not np.isnan(val):
                        faith_vals.append(val)
                
                if "answer_relevancy" in ragas:
                    val = ragas["answer_relevancy"]
                    if isinstance(val, (int, float)) and not np.isnan(val):
                        ans_rel_vals.append(val)
                
                if "context_precision" in ragas:
                    val = ragas["context_precision"]
                    if isinstance(val, (int, float)) and not np.isnan(val):
                        ctx_prec_vals.append(val)
                
                if "context_recall" in ragas:
                    val = ragas["context_recall"]
                    if isinstance(val, (int, float)) and not np.isnan(val):
                        ctx_rec_vals.append(val)
        
        # Crear figura con velocímetro principal y 4 mini-velocímetros
        fig = Figure(figsize=(16, 10))
        
        # Velocímetro principal (RAG Score global)
        ax_main = fig.add_subplot(2, 3, (1, 4))
        self._draw_gauge_on_ax(
            ax_main,
            value=rag_precision,
            title="Precisión del Sistema RAG (RAGAS)",
            subtitle=f"Basado en {len(all_ragas_metrics)} evaluaciones · Escala 0-1 (bajo = revisar retrieval/contexto)",
            max_value=1.0
        )
        
        # Mini velocímetros para cada métrica RAGAS
        metrics_info = [
            (faith_vals, "Faithfulness", "Fidelidad"),
            (ans_rel_vals, "Answer Relevancy", "Relevancia"),
            (ctx_prec_vals, "Context Precision", "Precisión Contexto"),
            (ctx_rec_vals, "Context Recall", "Recall Contexto"),
        ]
        
        for idx, (values, title_en, title_es) in enumerate(metrics_info, 2):
            ax = fig.add_subplot(2, 3, idx)
            if values and len(values) > 0:
                avg_val = _safe_nanmean(values)
                if not np.isnan(avg_val):
                    self._draw_gauge_on_ax(
                        ax,
                        value=avg_val,
                        title=title_es,
                        subtitle=f"{len(values)} muestras",
                        max_value=1.0
                    )
                else:
                    ax.text(0.5, 0.5, f'{title_es}\nNo disponible\n(NaN)', ha='center', va='center', fontsize=11, color='#999999')
                    ax.axis('off')
            else:
                ax.text(0.5, 0.5, f'{title_es}\nNo disponible', ha='center', va='center', fontsize=12, color='#999999')
                ax.axis('off')
        
        fig.suptitle('Evaluación de Precisión del Sistema RAG (RAGAS)', fontsize=16, fontweight='bold')
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        
        if export_only:
            return (fig, "Velocímetro RAG (RAGAS)")
        self._show_plot(fig)
        return None
    
    def _plot_damr_speedometers(self, export_only: bool = False) -> Optional[Tuple[Figure, str]]:
        """Genera velocímetros mostrando el promedio DAMR para cada modelo."""
        if not self.evaluation_results:
            if not export_only:
                messagebox.showwarning("Advertencia", "No hay datos para graficar. Ejecuta primero una evaluación (única o masiva).")
            return None
        
        logger.info(f"Generando velocímetros DAMR con {len(self.evaluation_results)} resultados")
        
        # Agrupar por modelo y calcular score DAMR promedio (normalizado 0-1 según perfil)
        model_damr = {}
        
        for res in self.evaluation_results:
            model = res["model"]
            if model not in model_damr:
                model_damr[model] = []
            
            damr = res.get("damr_metrics", {})
            if damr and not is_damr_invalid(damr):
                labels = damr["per_model"][0].get("labels", {})
                profile = res.get("profile", "tutor")
                score, denom = compute_damr_score(labels, profile)
                model_damr[model].append(score / denom)
        
        # Filtrar modelos con datos
        models_with_data = {m: scores for m, scores in model_damr.items() if scores}
        
        if not models_with_data:
            messagebox.showwarning("Advertencia", "No hay métricas DAMR disponibles. Asegúrate de marcar 'Calcular DAMR' en la evaluación.")
            return
        
        # Limitar a 6 modelos para que quepan bien
        if len(models_with_data) > 6:
            logger.warning(f"Limitando velocímetros a 6 modelos (hay {len(models_with_data)})")
            models_with_data = dict(list(models_with_data.items())[:6])
        
        # Calcular promedios
        model_avgs = {}
        for model, scores in models_with_data.items():
            model_avgs[model] = sum(scores) / len(scores)
        
        # Determinar layout
        num_models = len(model_avgs)
        if num_models <= 2:
            rows, cols = 1, num_models
        elif num_models <= 4:
            rows, cols = 2, 2
        else:
            rows, cols = 2, 3
        
        # Crear figura
        fig = Figure(figsize=(6 * cols, 5 * rows))
        
        for idx, (model, avg_score) in enumerate(model_avgs.items(), 1):
            ax = fig.add_subplot(rows, cols, idx)
            
            model_display = model if len(model) <= 25 else model[:22] + "..."
            num_evals = len(models_with_data[model])
            
            self._draw_gauge_on_ax(
                ax,
                value=avg_score,
                title=model_display,
                subtitle=f"{num_evals} evaluaciones",
                max_value=1.0
            )
        
        fig.suptitle('Calificación DAMR Promedio por Modelo (0-1, según perfil)', fontsize=16, fontweight='bold')
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        
        if export_only:
            return (fig, "Velocímetros DAMR por Modelo")
        self._show_plot(fig)
        return None
    
    def _export_all_graphs_to_html(self):
        """Genera un HTML con todos los gráficos disponibles y lo guarda en disco."""
        if not self.evaluation_results:
            messagebox.showwarning("Advertencia", "No hay datos para exportar. Ejecuta primero una evaluación (única o masiva).")
            return
        
        path = filedialog.asksaveasfilename(
            title="Guardar gráficos como HTML",
            defaultextension=".html",
            filetypes=[("HTML", "*.html"), ("Todos", "*.*")]
        )
        if not path:
            return
        
        builders = [
            ("Métricas RAGAS", lambda: self._plot_ragas(export_only=True)),
            ("Score DAMR", lambda: self._plot_damr(export_only=True)),
            ("Comparación de Modelos", lambda: self._plot_model_comparison(export_only=True)),
            ("Dimensiones DAMR", lambda: self._plot_damr_dimensions(export_only=True)),
            ("Radar DAMR", lambda: self._plot_damr_radar(export_only=True)),
            ("Dashboard", lambda: self._show_dashboard(export_only=True)),
            ("Velocímetro RAG", lambda: self._plot_rag_speedometer(export_only=True)),
            ("Velocímetros DAMR", lambda: self._plot_damr_speedometers(export_only=True)),
        ]
        
        import matplotlib.pyplot as plt
        
        parts = []
        for title, getter in builders:
            try:
                result = getter()
            except Exception as e:
                logger.warning(f"Omitting chart '{title}': {e}")
                continue
            if result is None:
                continue
            fig, chart_title = result
            try:
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
                buf.seek(0)
                b64 = base64.b64encode(buf.read()).decode("utf-8")
                parts.append(
                    f'<section class="chart">'
                    f'<h2>{chart_title}</h2>'
                    f'<img src="data:image/png;base64,{b64}" alt="{chart_title}" />'
                    f'</section>'
                )
            finally:
                plt.close(fig)
        
        if not parts:
            messagebox.showwarning("Advertencia", "No se pudo generar ningún gráfico con los datos actuales.")
            return
        
        html = (
            '<!DOCTYPE html>\n<html lang="es">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>Gráficos de Evaluación - Asistente Virtual RAG</title>\n'
            '<style>'
            'body{font-family:Segoe UI,Ubuntu,sans-serif;max-width:1200px;margin:0 auto;padding:20px;background:#f5f5f5;}'
            'h1{color:#333;border-bottom:2px solid #2196F3;}'
            '.chart{background:#fff;margin:24px 0;padding:20px;border-radius:8px;box-shadow:0 2px 8px rgba(0,0,0,.08);}'
            '.chart h2{color:#1565C0;margin-top:0;}'
            '.chart img{max-width:100%;height:auto;}'
            '.note{background:#E3F2FD;border-left:4px solid #2196F3;padding:12px 16px;margin:16px 0;font-size:14px;color:#1565C0;}'
            '</style>\n</head>\n<body>\n'
            '<h1>Gráficos de Evaluación</h1>\n'
            '<div class="note"><strong>Interpretación:</strong> RAGAS usa escala 0-1 (0.2 = 20%). '
            'Valores bajos pueden deberse a retrieval o contexto poco relevante. '
            'DAMR: tutor X/6 dim., QA X/4 dim. (Groundedness en RAGAS); solo se promedian evaluaciones válidas (sin error del juez).</div>\n'
            + "\n".join(parts) +
            '\n</body>\n</html>'
        )
        
        try:
            Path(path).write_text(html, encoding="utf-8")
            messagebox.showinfo("Éxito", f"Gráficos exportados correctamente a:\n{path}")
        except Exception as e:
            logger.error(f"Error guardando HTML: {e}")
            messagebox.showerror("Error", f"No se pudo guardar el archivo:\n{str(e)}")


def main():
    """Punto de entrada principal para la GUI de evaluación."""
    root = tk.Tk()
    app = EvaluationGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
