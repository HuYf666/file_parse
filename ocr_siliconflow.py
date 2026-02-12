#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SiliconFlow Qwen3-VL OCR 脚本
==============================

将图片或PDF转换为Markdown格式的文字。

依赖安装:
    pip install requests pymupdf pillow

    或者使用虚拟环境:
    python3 -m venv venv
    source venv/bin/activate
    pip install requests pymupdf pillow

使用示例:
    # 识别单张图片
    python ocr_siliconflow.py --image test.png

    # 识别PDF（会先转换为图片）
    python ocr_siliconflow.py --pdf doc.pdf

    # 批量识别目录
    python ocr_siliconflow.py --dir ./images
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from typing import Optional

import requests

# ==================== 配置 ====================
API_KEY = "sk-yfuctsduxrzgjypyzkvnbucrqqtchtvsngooolvwnqgetoak"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"

OUTPUT_DIR = "./ocr_results"
MODEL_PREFIX = "qwen"  # 输出文件名前缀，用于区分不同模型


def encode_image_to_base64(image_path: str) -> str:
    """将图片文件编码为base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_mime_type(filepath: str) -> str:
    """根据文件扩展名获取MIME类型"""
    ext = Path(filepath).suffix.lower()
    mime_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    return mime_types.get(ext, "image/png")


def call_vision_api(base64_image: str, mime_type: str = "image/png") -> str:
    """调用 SiliconFlow 视觉模型API"""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        }
                    },
                    {
                        "type": "text",
                        "text": "请识别图片中的所有文字内容，并以Markdown格式输出。保持原有的排版结构，包括标题、段落、列表等。如果图片中有表格，请用Markdown表格格式表示。"
                    }
                ]
            }
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
    }

    print(f"  调用 API，模型: {MODEL}...")
    response = requests.post(API_URL, headers=headers, json=payload, timeout=60)

    if response.status_code != 200:
        print(f"  API 错误: {response.status_code}")
        print(f"  响应内容: {response.text}")
        raise Exception(f"API 请求失败: {response.status_code}")

    result = response.json()
    content = result["choices"][0]["message"]["content"]
    return content


def get_output_path(stem: str) -> str:
    """生成输出路径，包含模型前缀"""
    return os.path.join(OUTPUT_DIR, f"{MODEL_PREFIX}_{stem}")


def process_image(image_path: str, output_prefix: str) -> str:
    """处理单张图片"""
    filename = os.path.basename(image_path)
    print(f"\n处理: {filename}")

    try:
        # 编码图片
        base64_img = encode_image_to_base64(image_path)
        mime_type = get_mime_type(image_path)

        # 调用API
        markdown = call_vision_api(base64_img, mime_type)

        # 保存结果
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        md_path = get_output_path(f"{output_prefix}.md")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# {filename}\n\n")
            f.write(markdown)

        print(f"  保存: {md_path}")
        print(f"  预览: {markdown[:200]}...")

        return md_path

    except Exception as e:
        print(f"  错误: {e}")
        return None


def process_pdf(pdf_path: str) -> list:
    """处理PDF文件（转换为图片后逐页识别）"""
    try:
        import fitz  # pymupdf
    except ImportError:
        print("错误: 需要安装 pymupdf")
        print("  pip install pymupdf")
        return []

    filename = Path(pdf_path).stem
    print(f"\n处理PDF: {os.path.basename(pdf_path)}")
    print("  转换PDF为图片...")

    try:
        # 打开PDF
        doc = fitz.open(pdf_path)
        print(f"  共 {doc.page_count} 页")

        all_markdown = []
        temp_files = []

        for i, page in enumerate(doc, 1):
            print(f"\n  第 {i}/{doc.page_count} 页:")

            # 渲染页面为图片
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x缩放提高清晰度
            img_bytes = pix.tobytes("png")

            # 转base64
            base64_img = base64.b64encode(img_bytes).decode("utf-8")

            # 识别
            markdown = call_vision_api(base64_img, "image/png")
            all_markdown.append(f"\n## 第 {i} 页\n\n{markdown}")

        doc.close()

        # 合并保存
        md_path = get_output_path(f"{filename}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# {filename}\n\n")
            f.write("\n".join(all_markdown))

        print(f"\n  保存: {md_path}")
        return [md_path]

    except Exception as e:
        print(f"  错误: {e}")
        return []


def main():
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(description="使用 SiliconFlow Qwen3-VL 进行OCR识别")
    parser.add_argument("--image", "-i", help="图片路径")
    parser.add_argument("--pdf", "-p", help="PDF文件路径")
    parser.add_argument("--dir", "-d", help="批量处理目录")
    parser.add_argument("--output", "-o", default=OUTPUT_DIR, help="输出目录")
    args = parser.parse_args()

    OUTPUT_DIR = args.output
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 50)
    print("SiliconFlow Qwen3-VL OCR")
    print("=" * 50)

    if args.dir:
        # 批量处理目录
        exts = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".pdf")
        files = []
        for f in os.listdir(args.dir):
            if f.lower().endswith(exts):
                files.append(os.path.join(args.dir, f))

        print(f"\n找到 {len(files)} 个文件")

        for f in files:
            if f.lower().endswith(".pdf"):
                process_pdf(f)
            else:
                stem = Path(f).stem
                process_image(f, stem)

    elif args.pdf:
        process_pdf(args.pdf)

    elif args.image:
        stem = Path(args.image).stem
        process_image(args.image, stem)

    else:
        print("\n使用方法:")
        print("  python ocr_siliconflow.py --image test.png")
        print("  python ocr_siliconflow.py --pdf doc.pdf")
        print("  python ocr_siliconflow.py --dir ./images")


if __name__ == "__main__":
    main()
