#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下载 Whisper small 模型
"""
from faster_whisper import WhisperModel
import os

print("正在下载 Whisper small 模型...")
print("这可能需要几分钟时间，请耐心等待...")
print()

# 下载 small 模型
# 模型会自动下载到: C:\Users\<用户名>\.cache\huggingface\hub
model = WhisperModel("small", device="cuda", compute_type="float16")

print()
print("✅ small 模型下载完成！")
print("模型存储位置: C:\\Users\\<你的用户名>>\\.cache\\huggingface\\hub")
