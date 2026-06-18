#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频字幕生成器 - 带GUI界面
使用 Whisper 模型为视频自动生成字幕
支持 NLLB-200 多语言翻译模型实时翻译为中文，生成双语字幕
"""

import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
from datetime import timedelta

# 设置 HuggingFace 镜像（国内加速）
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# ===== NLLB 模型配置 =====
NLLB_MODEL_NAME = "facebook/nllb-200-distilled-600M"

# Whisper 语言代码 → NLLB 语言代码映射
LANG_TO_NLLB = {
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "ru": "rus_Cyrl",
    "pt": "por_Latn",
    "it": "ita_Latn",
    "ar": "ara_Arab",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "tr": "tur_Latn",
    "sv": "swe_Latn",
    "uk": "ukr_Cyrl",
    "id": "ind_Latn",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "hi": "hin_Deva",
}

LANG_TARGET_ZH = "zho_Hans"  # 目标语言：中文

LANG_DISPLAY = {
    "auto": "自动检测",
    "en": "英语", "ja": "日语", "ko": "韩语", "fr": "法语",
    "de": "德语", "es": "西班牙语", "ru": "俄语", "ar": "阿拉伯语",
    "pt": "葡萄牙语", "it": "意大利语", "zh": "中文",
}


class SubtitleGeneratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("视频字幕生成器")
        self.root.geometry("800x600")
        self.root.minsize(720, 500)

        self.video_files = []
        self.model = None
        self.translator = None
        self.is_processing = False
        self.current_thread = None

        # 设置 HuggingFace 缓存目录
        hf_home = "E:\\Program Files\\Python312\\modles"
        os.environ.setdefault('HF_HOME', hf_home)
        os.environ.setdefault('HUGGINGFACE_HUB_CACHE', hf_home)
        os.environ.setdefault('TRANSFORMERS_CACHE', hf_home)
        self.local_model_root = hf_home

        self.model_size = tk.StringVar(value="small")
        self.model_path = tk.StringVar(value="small")
        self.device = tk.StringVar(value="cuda" if torch.cuda.is_available() else "cpu")

        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            default_compute = "int8" if cap[0] < 7 else "float16"
        else:
            default_compute = "int8"
        self.compute_type = tk.StringVar(value=default_compute)
        self.language = tk.StringVar(value="auto")

        self.enable_translate = tk.BooleanVar(value=False)
        self.translate_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.translator_models = {}  # 缓存已加载的翻译模型

        self.setup_ui()

    def setup_ui(self):
        """设置UI界面 - 左右两列布局（70:30）"""
        main_frame = ttk.Frame(self.root)
        main_frame.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # ===== 左列（60%） =====
        left_frame = ttk.Frame(main_frame, padding=5)
        left_frame.place(relx=0, rely=0, relwidth=0.6, relheight=1)
        left_frame.columnconfigure(0, weight=1)

        # --- Whisper 模型设置 ---
        row = 0
        model_frame = ttk.LabelFrame(left_frame, text="Whisper 语音识别模型", padding=5)
        model_frame.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=5)
        model_frame.columnconfigure(1, weight=1)

        ttk.Label(model_frame, text="模型:").grid(row=0, column=0, sticky=tk.W, padx=5)
        mc = ttk.Combobox(model_frame, textvariable=self.model_size,
                          values=["tiny", "base", "small", "medium", "large-v2"],
                          state="readonly", width=12)
        mc.grid(row=0, column=1, sticky=tk.W, padx=5)
        mc.bind("<<ComboboxSelected>>", self.on_model_change)
        ttk.Label(model_frame, text=f"  {self.device.get()} | {self.compute_type.get()}").grid(
            row=0, column=2, sticky=tk.W, padx=5)

        ttk.Label(model_frame, text="路径:").grid(row=1, column=0, sticky=tk.W, padx=5)
        pf = ttk.Frame(model_frame)
        pf.grid(row=1, column=1, columnspan=2, sticky=(tk.W, tk.E), padx=5)
        pf.columnconfigure(0, weight=1)
        ttk.Entry(pf, textvariable=self.model_path).grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        ttk.Button(pf, text="浏览", command=self.browse_model_path, width=10).grid(row=0, column=1)

        ttk.Label(model_frame, text="语言:").grid(row=2, column=0, sticky=tk.W, padx=5)
        lc = ttk.Combobox(model_frame, textvariable=self.language,
                          values=["auto", "zh", "en", "ja", "ko", "fr", "de", "es", "ru", "ar", "pt", "it"],
                          state="readonly", width=12)
        lc.grid(row=2, column=1, sticky=tk.W, padx=5)
        ttk.Label(model_frame, text="(auto=自动)", foreground="gray").grid(row=2, column=2, sticky=tk.W, padx=5)

        # --- 翻译设置 ---
        row += 1
        tf = ttk.LabelFrame(left_frame, text="翻译设置", padding=5)
        tf.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=5)
        tf.columnconfigure(0, weight=1)

        self.translate_check = ttk.Checkbutton(
            tf, text="启用实时翻译（双语字幕，自动下载对应语言模型）",
            variable=self.enable_translate, command=self.on_translate_toggle)
        self.translate_check.grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)

        # --- 视频文件 ---
        row += 1
        ff = ttk.LabelFrame(left_frame, text="视频文件", padding=5)
        ff.grid(row=row, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        ff.columnconfigure(0, weight=1)
        ff.rowconfigure(1, weight=1)
        left_frame.rowconfigure(row, weight=1)

        bf = ttk.Frame(ff)
        bf.grid(row=0, column=0, sticky=tk.W, pady=3)
        ttk.Button(bf, text="添加视频", command=self.add_videos, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="添加文件夹", command=self.add_folder, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="清空", command=self.clear_list, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(bf, text="移除", command=self.remove_selected, width=10).pack(side=tk.LEFT, padx=2)

        lf = ttk.Frame(ff)
        lf.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=3)
        lf.columnconfigure(0, weight=1)
        lf.rowconfigure(0, weight=1)
        sb = ttk.Scrollbar(lf)
        sb.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.file_listbox = tk.Listbox(lf, selectmode=tk.EXTENDED,
                                       yscrollcommand=sb.set, height=10)
        self.file_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        sb.config(command=self.file_listbox.yview)

        # --- 操作按钮 ---
        row += 1
        af = ttk.Frame(left_frame)
        af.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=5)
        self.start_btn = ttk.Button(af, text="▶ 开始生成字幕", command=self.start_processing, width=15)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        self.stop_btn = ttk.Button(af, text="⏹ 停止", command=self.stop_processing, state=tk.DISABLED, width=10)
        self.stop_btn.pack(side=tk.LEFT, padx=5)

        # --- 处理进度 ---
        row += 1
        pf2 = ttk.LabelFrame(left_frame, text="处理进度", padding=5)
        pf2.grid(row=row, column=0, sticky=(tk.W, tk.E), pady=5)
        pf2.columnconfigure(0, weight=1)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(pf2, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=3)
        self.status_label = ttk.Label(pf2, text="就绪")
        self.status_label.grid(row=1, column=0, sticky=tk.W, pady=2)
        self.current_file_label = ttk.Label(pf2, text="")
        self.current_file_label.grid(row=2, column=0, sticky=tk.W, pady=2)

        # ===== 右列（40%）：日志区域 =====
        right_frame = ttk.Frame(main_frame, padding=5)
        right_frame.place(relx=0.6, rely=0, relwidth=0.4, relheight=1)
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(0, weight=1)

        log_frame = ttk.LabelFrame(right_frame, text="日志", padding=5)
        log_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        # 日志文本框（系统状态信息通过 log() 输出到这里）
        self.log_text = scrolledtext.ScrolledText(log_frame, height=20, state=tk.DISABLED, font=("Consolas", 10))
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))


    # ===== UI 事件处理 =====

    def on_model_change(self, event=None):
        self.model_path.set(self.model_size.get())

    def on_translate_toggle(self):
        # Opus-MT自动管理，无需额外UI操作
        pass

    def browse_model_path(self):
        path = filedialog.askdirectory(title="选择Whisper模型目录")
        if path:
            self.model_path.set(path)

    # 移除 browse_nllb_path 方法（Opus-MT自动下载）

    def add_videos(self):
        files = filedialog.askopenfilenames(
            title="选择视频文件",
            filetypes=[("视频文件", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.webm *.m4v *.ts"),
                       ("所有文件", "*.*")])
        for f in files:
            if f not in self.video_files:
                self.video_files.append(f)
                self.file_listbox.insert(tk.END, os.path.basename(f))

    def add_folder(self):
        folder = filedialog.askdirectory(title="选择包含视频的文件夹")
        if folder:
            video_exts = {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v', '.ts'}
            for root_dir, dirs, files in os.walk(folder):
                for file in files:
                    if any(file.lower().endswith(ext) for ext in video_exts):
                        full_path = os.path.join(root_dir, file)
                        if full_path not in self.video_files:
                            self.video_files.append(full_path)
                            self.file_listbox.insert(tk.END, os.path.basename(full_path))

    def clear_list(self):
        self.video_files.clear()
        self.file_listbox.delete(0, tk.END)

    def remove_selected(self):
        selected = self.file_listbox.curselection()
        for index in reversed(selected):
            self.video_files.pop(index)
            self.file_listbox.delete(index)

    def log(self, message):
        def _log():
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, f"{message}\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)
        self.root.after(0, _log)

    # ===== 工具方法 =====

    def format_time(self, seconds):
        td = timedelta(seconds=seconds)
        return str(td)[:-3]

    def seconds_to_srt_time(self, seconds):
        td = timedelta(seconds=seconds)
        hours, remainder = divmod(td.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        milliseconds = td.microseconds // 1000
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"

    # ===== 模型加载 =====

    def load_whisper_model(self):
        """加载Whisper模型（自动检测GPU并强制使用）"""
        model_path = self.model_path.get().strip()

        if torch.cuda.is_available():
            device = "cuda"
            cap = torch.cuda.get_device_capability()
            gpu_name = torch.cuda.get_device_name(0)
            compute_type = "int8" if cap[0] < 7 else "float16"
            self.log(f"✅ 检测到 GPU: {gpu_name} (计算能力 {cap[0]}.{cap[1]})")
            self.log(f"   使用设备: cuda | 计算类型: {compute_type}")
        else:
            device = "cpu"
            compute_type = "int8"
            self.log("⚠️ 未检测到 GPU，使用 CPU 推理")

        self.log(f"正在加载 Whisper 模型: {model_path}")

        try:
            kwargs = {"device": device, "compute_type": compute_type}
            if os.path.isdir(model_path):
                self.model = WhisperModel(model_path, **kwargs)
            else:
                self.log(f"从本地缓存加载: {self.local_model_root}")
                self.model = WhisperModel(model_path, download_root=self.local_model_root, **kwargs)
            self.log("✅ Whisper 模型加载成功！")
            return True
        except Exception as e:
            self.log(f"❌ Whisper 模型加载失败: {str(e)}")
            return False

    def load_nllb_model(self):
        """加载NLLB翻译模型（单个模型覆盖所有语言，自动下载并缓存）"""
        if "nllb" in self.translator_models:
            return self.translator_models["nllb"]

        device = self.translate_device
        self.log(f"正在加载 NLLB 翻译模型: {NLLB_MODEL_NAME} ({device})")
        self.log(f"   该模型支持200种语言互译，仅需下载一次")

        try:
            tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_NAME)
            model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_NAME)
            model = model.to(device)
            model.eval()

            self.translator_models["nllb"] = {
                "model": model,
                "tokenizer": tokenizer,
                "device": device,
            }
            self.log(f"✅ NLLB 翻译模型加载成功！")
            return self.translator_models["nllb"]
        except Exception as e:
            self.log(f"❌ NLLB 翻译模型加载失败: {str(e)}")
            return None

    def translate_text(self, text, source_lang_code):
        if not text.strip():
            return text
        
        # 中文不需要翻译
        if source_lang_code == "zh":
            return text
            
        # 检查源语言是否在 NLLB 支持范围内
        source_nllb = LANG_TO_NLLB.get(source_lang_code)
        if not source_nllb:
            self.log(f"⚠️ 语言 '{LANG_DISPLAY.get(source_lang_code, source_lang_code)}' 暂不支持翻译，保留原文")
            return text

        translator = self.load_nllb_model()
        if not translator:
            return text

        try:
            model = translator["model"]
            tokenizer = translator["tokenizer"]
            device = translator["device"]

            # 设置源语言和目标语言标记
            tokenizer.src_lang = source_nllb

            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                translated = model.generate(
                    **inputs,
                    forced_bos_token_id=tokenizer.convert_tokens_to_ids(LANG_TARGET_ZH),
                    max_new_tokens=256,
                    num_beams=4,
                    length_penalty=1.0
                )

            result = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
            return result
        except Exception as e:
            self.log(f"⚠️ 翻译失败: {str(e)[:80]}")
            return text

    # ===== 字幕生成 =====

    def generate_subtitle(self, video_path, output_path):
        try:
            language = None if self.language.get() == "auto" else self.language.get()
            do_translate = self.enable_translate.get()

            segments, info = self.model.transcribe(
                video_path, language=language, task="transcribe",
                beam_size=5, best_of=5, condition_on_previous_text=True)

            detected_lang = info.language
            self.log(f"检测到语言: {LANG_DISPLAY.get(detected_lang, detected_lang)} "
                     f"(置信度: {info.language_probability:.2f})")

            if do_translate and detected_lang == "zh":
                self.log("检测到中文，无需翻译")
                do_translate = False
            elif do_translate and detected_lang not in LANG_TO_NLLB:
                self.log(f"⚠️ 检测到语言 {detected_lang} 暂不支持翻译，保留原文")
                do_translate = False

            with open(output_path, 'w', encoding='utf-8') as f:
                for i, segment in enumerate(segments, 1):
                    if not self.is_processing:
                        break
                    start_time = self.seconds_to_srt_time(segment.start)
                    end_time = self.seconds_to_srt_time(segment.end)
                    text = segment.text.strip()
                    f.write(f"{i}\n{start_time} --> {end_time}\n")
                    if do_translate:
                        translated = self.translate_text(text, detected_lang)
                        f.write(f"{text}\n{translated}\n\n")
                        if i % 10 == 0:
                            self.log(f"  已翻译 {i} 条字幕...")
                    else:
                        f.write(f"{text}\n\n")
            return True
        except Exception as e:
            self.log(f"❌ 生成字幕失败: {str(e)}")
            return False

    def process_videos(self):
        total = len(self.video_files)
        for i, video_path in enumerate(self.video_files):
            if not self.is_processing:
                break
            video_name = os.path.basename(video_path)
            self.root.after(0, lambda n=video_name, idx=i: self.current_file_label.config(
                text=f"正在处理: {n} ({idx+1}/{total})"))
            self.log(f"\n{'='*50}")
            self.log(f"处理文件 {i+1}/{total}: {video_name}")

            if not os.path.exists(video_path):
                self.log(f"❌ 文件不存在: {video_path}")
                continue

            video_dir = os.path.dirname(video_path)
            video_name_no_ext = os.path.splitext(video_name)[0]
            output_path = os.path.join(video_dir, f"{video_name_no_ext}.srt")

            if os.path.exists(output_path):
                self.log(f"⚠️ 字幕文件已存在，将覆盖: {output_path}")

            start_time = time.time()
            success = self.generate_subtitle(video_path, output_path)
            elapsed = time.time() - start_time

            if success:
                self.log(f"✅ 字幕生成成功: {output_path}")
                self.log(f"   耗时: {self.format_time(int(elapsed))}")
            else:
                self.log(f"❌ 字幕生成失败: {video_name}")

            progress = ((i + 1) / total) * 100
            self.root.after(0, lambda p=progress: self.progress_var.set(p))
            self.root.after(0, lambda idx=i: self.status_label.config(
                text=f"进度: {idx+1}/{total} ({((idx+1)/total)*100:.1f}%)"))

        self.is_processing = False
        self.root.after(0, lambda: self.progress_var.set(100))
        self.root.after(0, lambda: self.status_label.config(text="处理完成！"))
        self.root.after(0, lambda: self.current_file_label.config(text=""))
        self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
        self.root.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))
        self.log(f"\n{'='*50}")
        self.log("🎉 所有文件处理完成！")

    def start_processing(self):
        if not self.video_files:
            messagebox.showwarning("警告", "请先添加视频文件！")
            return
        self.is_processing = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.progress_var.set(0)
        self.status_label.config(text="正在加载模型...")
        self.current_file_label.config(text="")
        self.current_thread = threading.Thread(target=self._load_and_process)
        self.current_thread.daemon = True
        self.current_thread.start()

    def _load_and_process(self):
        if not self.load_whisper_model():
            self.root.after(0, lambda: messagebox.showerror("错误", "Whisper 模型加载失败，请检查模型路径！"))
            self.is_processing = False
            self.root.after(0, lambda: self.start_btn.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.stop_btn.config(state=tk.DISABLED))
            self.root.after(0, lambda: self.status_label.config(text="模型加载失败"))
            return
        if self.enable_translate.get():
            self.root.after(0, lambda: self.status_label.config(text="翻译模型将按需加载..."))
            self.log("✅ 翻译功能已启用（模型将按需自动加载）")
        self.root.after(0, lambda: self.status_label.config(text="准备处理..."))
        self.process_videos()

    def stop_processing(self):
        self.is_processing = False
        self.status_label.config(text="正在停止...")
        self.log("⏹ 用户请求停止处理")


if __name__ == "__main__":
    root = tk.Tk()
    app = SubtitleGeneratorApp(root)
    root.mainloop()