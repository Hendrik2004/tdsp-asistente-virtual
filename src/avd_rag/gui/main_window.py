"""
Interfaz gráfica para el Asistente Virtual Educativo RAG.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from typing import Optional
import threading

from avd_rag.rag import rag_query
from avd_rag.rag.generator import detect_profile_from_question
from avd_rag.config.models import GEN_MODEL_DEFAULT, CANDIDATE_GEN_MODELS, JUDGE_MODEL_DEFAULT
from avd_rag.evaluation.llm_judge import ask_judge, build_judge_prompt, context_to_str
from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)


class RAGAssistantGUI:
    """Ventana principal de la interfaz gráfica."""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Asistente Virtual Educativo - RAG")
        self.root.geometry("1000x700")
        
        # Variables
        self.current_model = tk.StringVar(value=GEN_MODEL_DEFAULT)
        self.profile_mode = tk.StringVar(value="tutor")
        self.top_k = tk.IntVar(value=6)
        self.is_processing = False
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Configura la interfaz de usuario."""
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configurar grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Título
        title_label = ttk.Label(
            main_frame,
            text="Asistente Virtual Educativo",
            font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Panel de configuración
        config_frame = ttk.LabelFrame(main_frame, text="Configuración", padding="10")
        config_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Modelo
        ttk.Label(config_frame, text="Modelo:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        model_combo = ttk.Combobox(
            config_frame,
            textvariable=self.current_model,
            values=CANDIDATE_GEN_MODELS,
            state="readonly",
            width=30
        )
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=(0, 20))
        
        # Perfil
        ttk.Label(config_frame, text="Perfil:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        profile_combo = ttk.Combobox(
            config_frame,
            textvariable=self.profile_mode,
            values=["auto", "tutor", "qa", "qa_strict"],
            state="readonly",
            width=15
        )
        profile_combo.grid(row=0, column=3, sticky=tk.W, padx=(0, 20))
        
        # Variable para habilitar/deshabilitar cálculo de métricas DAMR
        self.calculate_damr = tk.BooleanVar(value=True)
        damr_check = ttk.Checkbutton(
            config_frame,
            text="Calcular DAMR",
            variable=self.calculate_damr
        )
        damr_check.grid(row=0, column=6, sticky=tk.W, padx=(20, 0))
        
        # Top-K
        ttk.Label(config_frame, text="Top-K:").grid(row=0, column=4, sticky=tk.W, padx=(0, 5))
        topk_spin = ttk.Spinbox(
            config_frame,
            from_=1,
            to=20,
            textvariable=self.top_k,
            width=10
        )
        topk_spin.grid(row=0, column=5, sticky=tk.W)
        
        # Área de pregunta
        question_frame = ttk.LabelFrame(main_frame, text="Pregunta", padding="10")
        question_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        question_frame.columnconfigure(0, weight=1)
        question_frame.rowconfigure(0, weight=1)
        
        self.question_text = scrolledtext.ScrolledText(
            question_frame,
            height=5,
            wrap=tk.WORD,
            font=("Arial", 11)
        )
        self.question_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Botón de envío
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=(0, 10))
        
        self.submit_button = ttk.Button(
            button_frame,
            text="Enviar Pregunta",
            command=self._on_submit,
            state=tk.NORMAL
        )
        self.submit_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.clear_button = ttk.Button(
            button_frame,
            text="Limpiar",
            command=self._on_clear
        )
        self.clear_button.pack(side=tk.LEFT)
        
        # Crear notebook para respuestas y métricas
        response_notebook = ttk.Notebook(main_frame)
        response_notebook.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S))
        main_frame.rowconfigure(4, weight=1)
        
        # Pestaña de respuesta
        response_frame = ttk.Frame(response_notebook, padding="10")
        response_notebook.add(response_frame, text="Respuesta")
        response_frame.columnconfigure(0, weight=1)
        response_frame.rowconfigure(0, weight=1)
        
        self.response_text = scrolledtext.ScrolledText(
            response_frame,
            height=15,
            wrap=tk.WORD,
            font=("Arial", 11),
            state=tk.DISABLED
        )
        self.response_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Pestaña de métricas DAMR
        metrics_frame = ttk.Frame(response_notebook, padding="10")
        response_notebook.add(metrics_frame, text="Métricas DAMR")
        metrics_frame.columnconfigure(0, weight=1)
        metrics_frame.rowconfigure(0, weight=1)
        
        # Treeview para mostrar métricas DAMR
        metrics_tree = ttk.Treeview(
            metrics_frame,
            columns=("valor", "deseado", "estado"),
            show="tree headings",
            height=12
        )
        metrics_tree.heading("#0", text="Dimensión")
        metrics_tree.heading("valor", text="Valor")
        metrics_tree.heading("deseado", text="Deseado")
        metrics_tree.heading("estado", text="Estado")
        metrics_tree.column("#0", width=200)
        metrics_tree.column("valor", width=150)
        metrics_tree.column("deseado", width=150)
        metrics_tree.column("estado", width=100)
        
        metrics_scroll = ttk.Scrollbar(metrics_frame, orient=tk.VERTICAL, command=metrics_tree.yview)
        metrics_tree.configure(yscrollcommand=metrics_scroll.set)
        
        metrics_tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        metrics_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        self.metrics_tree = metrics_tree
        
        # Barra de estado
        self.status_bar = ttk.Label(
            main_frame,
            text="Listo",
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        self.status_bar.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E))
    
    def _on_submit(self):
        """Maneja el envío de la pregunta."""
        if self.is_processing:
            return
        
        question = self.question_text.get("1.0", tk.END).strip()
        if not question:
            messagebox.showwarning("Advertencia", "Por favor, ingresa una pregunta.")
            return
        
        # Deshabilitar botón y mostrar estado
        self.is_processing = True
        self.submit_button.config(state=tk.DISABLED)
        self.status_bar.config(text="Procesando...")
        self.response_text.config(state=tk.NORMAL)
        self.response_text.delete("1.0", tk.END)
        self.response_text.insert("1.0", "Procesando tu pregunta...\n\n")
        self.response_text.config(state=tk.DISABLED)
        self.root.update()
        
        # Ejecutar en hilo separado para no bloquear UI
        thread = threading.Thread(
            target=self._process_question,
            args=(question,),
            daemon=True
        )
        thread.start()
    
    def _process_question(self, question: str):
        """Procesa la pregunta en un hilo separado."""
        try:
            # Detectar perfil automáticamente si está seleccionado "auto"
            profile = self.profile_mode.get()
            if profile == "auto":
                profile = detect_profile_from_question(question)
                logger.info(f"Perfil detectado automáticamente: {profile}")
            
            result = rag_query(
                query=question,
                model=self.current_model.get(),
                k=self.top_k.get(),
                profile=profile,
            )
            
            # Calcular métricas DAMR si está habilitado
            damr_metrics = None
            calculate_damr_enabled = self.calculate_damr.get()
            logger.info(f"Calcular DAMR habilitado: {calculate_damr_enabled}")
            
            if calculate_damr_enabled:
                try:
                    logger.info("Iniciando cálculo de métricas DAMR...")
                    ctx_str = context_to_str(result.get("context", []))
                    candidates = [{
                        "model": self.current_model.get(),
                        "raw_answer": result.get("raw_answer", ""),
                        "styled_answer": result.get("styled_answer", ""),
                    }]
                    judge_prompt = build_judge_prompt(question, ctx_str, candidates, profile=profile)
                    logger.info(f"Llamando a LLM-as-a-Judge con modelo: {JUDGE_MODEL_DEFAULT}")
                    judge_result = ask_judge(judge_prompt, judge_model=JUDGE_MODEL_DEFAULT)
                    damr_metrics = judge_result
                    logger.info(f"Métricas DAMR calculadas: {damr_metrics}")
                except Exception as e:
                    logger.error(f"Error calculando métricas DAMR: {e}", exc_info=True)
                    damr_metrics = {"error": str(e)}
            else:
                logger.info("Cálculo de DAMR deshabilitado")
            
            # Actualizar UI en el hilo principal
            self.root.after(0, self._update_response, result, profile, damr_metrics)
            
        except Exception as e:
            logger.exception(f"Error procesando pregunta: {e}")
            error_msg = f"Error al procesar la pregunta:\n{str(e)}"
            self.root.after(0, self._show_error, error_msg)
    
    def _update_response(self, result: dict, profile: str, damr_metrics: Optional[dict] = None):
        """Actualiza el área de respuesta con el resultado."""
        self.response_text.config(state=tk.NORMAL)
        self.response_text.delete("1.0", tk.END)
        
        # Respuesta principal
        styled_answer = result.get("styled_answer", result.get("raw_answer", ""))
        self.response_text.insert("1.0", styled_answer)
        
        # Información adicional
        elapsed = result.get("elapsed_sec", 0)
        model = result.get("model", "Unknown")
        context_count = len(result.get("context", []))
        
        info_text = f"\n\n{'='*60}\n"
        info_text += f"Modelo: {model} | Perfil: {profile} | Tiempo: {elapsed:.2f}s | Contextos: {context_count}\n"
        info_text += f"{'='*60}\n"
        
        # Mostrar contextos
        if context_count > 0:
            info_text += "\nContextos utilizados:\n"
            for i, ctx in enumerate(result.get("context", [])[:3], 1):
                title = ctx.get("title", "Unknown")
                score = ctx.get("score", 0)
                info_text += f"  {i}. {title} (score: {score:.3f})\n"
        
        self.response_text.insert(tk.END, info_text)
        self.response_text.config(state=tk.DISABLED)
        
        # Actualizar métricas DAMR
        self._update_damr_metrics(damr_metrics, profile)
        
        # Restaurar estado
        self.is_processing = False
        self.submit_button.config(state=tk.NORMAL)
        elapsed = result.get("elapsed_sec", 0)
        self.status_bar.config(text=f"Listo | Perfil: {profile} | Tiempo: {elapsed:.2f}s")
    
    def _update_damr_metrics(self, damr_metrics: Optional[dict], profile: str):
        """Actualiza la tabla de métricas DAMR."""
        logger.info(f"Actualizando tabla DAMR. Métricas recibidas: {damr_metrics is not None}")
        
        # Limpiar tabla
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)
        
        if not damr_metrics:
            logger.warning("No hay métricas DAMR para mostrar")
            self.metrics_tree.insert("", tk.END, text="Sin datos", values=("", "", "No se calcularon métricas"))
            return
        
        if "error" in damr_metrics:
            error_msg = damr_metrics.get("error", "Error desconocido")
            logger.error(f"Error en métricas DAMR: {error_msg}")
            self.metrics_tree.insert("", tk.END, text="Error", values=("", "", error_msg))
            return
        
        # Obtener métricas del primer modelo evaluado. Solo mostramos las 6 dimensiones DAMR
        # que entran en el score (groundedness va con RAGAS, no se muestra aquí).
        from avd_rag.evaluation.llm_judge import _desired_for_profile, get_scored_dimensions
        
        per_model = damr_metrics.get("per_model", [])
        if not per_model:
            self.metrics_tree.insert("", tk.END, text="Sin datos", values=("", "", "No hay datos de evaluación"))
            return
        
        labels = per_model[0].get("labels", {})
        desired = _desired_for_profile(profile)
        scored_dims = get_scored_dimensions(profile)
        
        # Mapeo de dimensiones (solo las 6 que entran en el score; groundedness en RAGAS)
        dimension_names = {
            "revealing_answer": "Revelación de Respuesta",
            "providing_guidance": "Provisión de Guía",
            "actionability": "Accionabilidad",
            "coherence": "Coherencia",
            "tutor_tone": "Tono del Tutor",
            "human_likeness": "Semejanza Humana",
        }
        
        # Insertar métricas en la tabla (solo dimensiones DAMR del score)
        for dim in scored_dims:
            valor = labels.get(dim, "N/A")
            deseado = desired.get(dim, "N/A")
            
            # Determinar estado (OK si coincide con lo deseado, ERROR si no)
            if deseado and valor == deseado:
                estado = "OK"
            elif deseado == "N/A" or valor == "N/A":
                estado = "-"
            else:
                estado = "X"
            
            dim_name = dimension_names.get(dim, dim)
            self.metrics_tree.insert("", tk.END, text=dim_name, values=(valor, deseado or "-", estado))
    
    def _show_error(self, error_msg: str):
        """Muestra un error en la UI."""
        self.response_text.config(state=tk.NORMAL)
        self.response_text.delete("1.0", tk.END)
        self.response_text.insert("1.0", f"ERROR: {error_msg}")
        self.response_text.config(state=tk.DISABLED)
        
        self.is_processing = False
        self.submit_button.config(state=tk.NORMAL)
        self.status_bar.config(text="Error")
        
        messagebox.showerror("Error", error_msg)
    
    def _on_clear(self):
        """Limpia las áreas de texto."""
        self.question_text.delete("1.0", tk.END)
        self.response_text.config(state=tk.NORMAL)
        self.response_text.delete("1.0", tk.END)
        self.response_text.config(state=tk.DISABLED)
        self.status_bar.config(text="Listo")


def main():
    """Punto de entrada principal para la GUI."""
    root = tk.Tk()
    app = RAGAssistantGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
