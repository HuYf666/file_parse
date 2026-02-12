#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PaddleOCR-VL-1.5 硅基流动 API 测试脚本（无需本地 GPU）
======================================================

通过调用硅基流动(SiliconFlow)的 PaddleOCR-VL-1.5 API，
测试图片/PDF 的实际识别精度。

API 为同步接口，直接返回结果。

========== 使用前准备 ==========

1. 打开 https://cloud.siliconflow.cn/models?target=PaddlePaddle/PaddleOCR-VL-1.5
2. 注册/登录后，在控制台获取 API Key
3. 将 API Key 填入下方常量，或通过命令行 / 环境变量传入

========== 依赖安装 ==========

pip install requests pymupdf

========== 使用示例 ==========

# 识别单张图片
python test_paddleocr_remote.py --image invoice.png

# 识别 PDF 文件
python test_paddleocr_remote.py --pdf report.pdf

# 批量识别整个目录
python test_paddleocr_remote.py --dir ./test_images

# 通过命令行传入 API Key
python test_paddleocr_remote.py --image a.png --api-key "sk-xxx"
"""

import argparse
import base64
import glob
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, List, Tuple

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("PaddleOCR-VL-Test")

# ================================================================
# ★★★ 在这里填写你的 API Key（或通过环境变量 / 命令行传入）★★★
# 获取地址：https://cloud.siliconflow.cn
# ================================================================
DEFAULT_API_KEY = os.environ.get("SILICONFLOW_API_KEY", "sk-yfuctsduxrzgjypyzkvnbucrqqtchtvsngooolvwnqgetoak")

# API 配置
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "PaddlePaddle/PaddleOCR-VL-1.5"

# 官方 demo 测试图片
DEMO_IMAGES = {
    "通用OCR":     "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_ocr_002.png",
    "表格识别":    "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/table_recognition.jpg",
    "公式识别":    "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_formula_recognition.png",
    "文档解析":    "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png",
}

OUTPUT_DIR = "./ocr_results"
MODEL_PREFIX = "paddleocr"  # 输出文件名前缀，用于区分不同模型


# ================================================================
# 核心 API 调用
# ================================================================

class PaddleOCRRemote:
    """PaddleOCR-VL 硅基流动 API 客户端"""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError(
                "缺少 API Key！请先到 https://cloud.siliconflow.cn 获取 API Key，\n"
                "然后通过以下任一方式传入：\n"
                "  1. 编辑脚本顶部 DEFAULT_API_KEY\n"
                "  2. 设置环境变量 SILICONFLOW_API_KEY\n"
                "  3. 命令行参数 --api-key"
            )
        self.api_key = api_key
        self.api_url = API_URL
        self.model = MODEL

    def _get_mime_type(self, filepath: str) -> str:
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

    def _file_to_base64(self, filepath: str) -> str:
        """读取本地文件并转为 base64"""
        with open(filepath, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _download_to_base64(self, url: str) -> Tuple[str, str]:
        """下载远程图片并转 base64，返回 (base64_str, filename)"""
        log.info(f"  下载图片: {url}")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        b64 = base64.b64encode(resp.content).decode("utf-8")
        filename = url.split("/")[-1]
        return b64, filename

    def recognize_base64(self, base64_image: str, mime_type: str = "image/png") -> dict:
        """
        识别 base64 编码的图片
        同步调用，直接返回结果
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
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
                            "text": "OCR识别图片中的所有文字，按原文排版输出。只输出纯文字内容，不要输出任何坐标标记、不要输出<LOC>标签、不要输出任何方框符号或位置信息。保持原文的换行和段落结构。"
                        }
                    ]
                }
            ],
            "temperature": 0.01,
            "max_tokens": 8192,
            "top_p": 0.9,
        }

        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=60)

        if resp.status_code != 200:
            log.error(f"API 错误: {resp.status_code}")
            log.error(f"响应内容: {resp.text}")
            resp.raise_for_status()

        result = resp.json()
        # 提取返回的文本内容
        content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
        return {"markdown": content, "raw": result}

    def recognize_file(self, filepath: str) -> dict:
        """识别本地文件（图片）"""
        file_b64 = self._file_to_base64(filepath)
        mime_type = self._get_mime_type(filepath)
        return self.recognize_base64(file_b64, mime_type)

    def recognize_url(self, url: str) -> dict:
        """识别远程图片 URL"""
        file_b64, _ = self._download_to_base64(url)
        return self.recognize_base64(file_b64, "image/png")

    def recognize_pdf(self, pdf_path: str) -> dict:
        """识别 PDF 文件（转换为图片后逐页识别）"""
        try:
            import fitz  # pymupdf
        except ImportError:
            raise ImportError("需要安装 pymupdf: pip install pymupdf")

        filename = Path(pdf_path).stem
        log.info(f"  转换PDF为图片...")

        doc = fitz.open(pdf_path)
        all_markdown = []

        for i, page in enumerate(doc, 1):
            log.info(f"  处理第 {i}/{doc.page_count} 页...")

            # 渲染页面为图片
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_bytes = pix.tobytes("png")
            base64_img = base64.b64encode(img_bytes).decode("utf-8")

            result = self.recognize_base64(base64_img, "image/png")
            all_markdown.append(f"\n## 第 {i} 页\n\n{result['markdown']}")

        doc.close()

        combined_md = f"# {filename}\n\n" + "\n".join(all_markdown)
        return {"markdown": combined_md}


# ================================================================
# 结果解析与展示
# ================================================================

def clean_ocr_text(text: str) -> str:
    """清理OCR输出中的坐标标记和特殊符号"""
    # 移除 <|LOC_数字|> 格式的坐标标记
    text = re.sub(r'<\|LOC_\d+\|>', '', text)
    # 移除其他可能的LOC标记变体
    text = re.sub(r'<LOC[_:].*?>', '', text, flags=re.IGNORECASE)
    # 移除连续空格
    text = re.sub(r' +', ' ', text)
    return text.strip()

def extract_markdown(result: dict) -> str:
    """从 API 返回结果中提取 Markdown 文本"""
    if isinstance(result, dict):
        # 硅基流动 API 返回格式
        if "markdown" in result:
            return clean_ocr_text(result["markdown"])
        # 兼容其他格式
        r = result.get("result", result)
        if isinstance(r, dict) and "markdown" in r:
            return clean_ocr_text(r["markdown"])
        if isinstance(r, str):
            return clean_ocr_text(r)

    return json.dumps(result, ensure_ascii=False, indent=2)


def save_result(output_path: str, raw_json: dict, markdown: str):
    """保存识别结果"""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # 保存原始 JSON
    json_path = output_path + ".json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(raw_json, f, ensure_ascii=False, indent=2)

    # 保存 Markdown
    md_path = output_path + ".md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    return json_path, md_path


def get_output_path(stem: str) -> str:
    """生成输出路径，包含模型前缀"""
    return os.path.join(OUTPUT_DIR, f"{MODEL_PREFIX}_{stem}")


def truncate(text: str, max_len: int = 600) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len] + f"\n  ... (共 {len(text)} 字符，已截断显示)"


# ================================================================
# 测试流程
# ================================================================

def test_single_file(client: PaddleOCRRemote, filepath: str, label: str = ""):
    """测试单个本地文件"""
    tag = label or os.path.basename(filepath)
    print(f"\n{'─' * 60}")
    print(f"  📄 {tag}")
    print(f"  📂 {filepath}")

    try:
        start = time.time()

        # 判断是否为 PDF
        if filepath.lower().endswith(".pdf"):
            raw_result = client.recognize_pdf(filepath)
        else:
            raw_result = client.recognize_file(filepath)

        elapsed = time.time() - start

        markdown = extract_markdown(raw_result)

        # 保存结果
        stem = Path(filepath).stem
        out_base = get_output_path(stem)
        json_p, md_p = save_result(out_base, raw_result, markdown)

        print(f"  ✅ 识别完成 | 耗时 {elapsed:.1f}s")
        print(f"  💾 JSON: {json_p}")
        print(f"  💾 Markdown: {md_p}")
        print(f"  📝 内容预览:")
        for line in truncate(markdown).split("\n"):
            print(f"      {line}")

        return True, elapsed

    except Exception as e:
        elapsed = time.time() - start
        print(f"  ❌ 失败 | 耗时 {elapsed:.1f}s | 错误: {e}")
        return False, elapsed


def test_url(client: PaddleOCRRemote, url: str, label: str = ""):
    """测试远程图片 URL"""
    tag = label or url.split("/")[-1]
    print(f"\n{'─' * 60}")
    print(f"  🌐 {tag}")
    print(f"  🔗 {url}")

    try:
        start = time.time()
        raw_result = client.recognize_url(url)
        elapsed = time.time() - start

        markdown = extract_markdown(raw_result)

        # 保存结果
        stem = Path(url.split("/")[-1]).stem
        out_base = get_output_path(f"demo_{stem}")
        json_p, md_p = save_result(out_base, raw_result, markdown)

        print(f"  ✅ 识别完成 | 耗时 {elapsed:.1f}s")
        print(f"  💾 JSON: {json_p}")
        print(f"  💾 Markdown: {md_p}")
        print(f"  📝 内容预览:")
        for line in truncate(markdown).split("\n"):
            print(f"      {line}")

        return True, elapsed

    except Exception as e:
        elapsed = time.time() - start
        print(f"  ❌ 失败 | 耗时 {elapsed:.1f}s | 错误: {e}")
        return False, elapsed


def run_demo_test(client: PaddleOCRRemote):
    """使用官方 demo 图片进行测试"""
    print_banner("使用官方 Demo 图片测试")
    results = []

    for label, url in DEMO_IMAGES.items():
        ok, t = test_url(client, url, label)
        results.append((label, ok, t))

    print_summary(results)


def run_file_test(client: PaddleOCRRemote, filepaths: List[str]):
    """测试本地文件列表"""
    print_banner("测试本地文件")
    results = []

    for fp in filepaths:
        ok, t = test_single_file(client, fp)
        results.append((os.path.basename(fp), ok, t))

    print_summary(results)


def run_dir_test(client: PaddleOCRRemote, dirpath: str):
    """测试目录下所有图片和 PDF"""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.tif", "*.pdf")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(dirpath, ext)))
        files.extend(glob.glob(os.path.join(dirpath, ext.upper())))
    files = sorted(set(files))

    if not files:
        log.error(f"目录 {dirpath} 下未找到支持的文件 (png/jpg/bmp/tiff/pdf)")
        return

    log.info(f"在 {dirpath} 找到 {len(files)} 个文件")
    run_file_test(client, files)


# ================================================================
# 打印
# ================================================================

def print_banner(title: str):
    w = 60
    print(f"\n{'=' * w}")
    print(f"  {title}")
    print(f"{'=' * w}")


def print_summary(results: list):
    print_banner("测试汇总")

    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    total_time = sum(t for _, _, t in results)

    print(f"\n  📊 总计: {total} 项  |  ✅ 通过: {passed}  |  ❌ 失败: {total - passed}")
    print(f"  ⏱  总耗时: {total_time:.1f}s")
    print()
    print(f"  {'文件':<20} {'状态':<6} {'耗时':>8}")
    print(f"  {'-' * 36}")
    for name, ok, t in results:
        s = "✅" if ok else "❌"
        print(f"  {name:<20} {s:<6} {t:>6.1f}s")

    print(f"\n  📁 结果目录: {os.path.abspath(OUTPUT_DIR)}")
    print()


# ================================================================
# 入口
# ================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="PaddleOCR-VL-1.5 硅基流动 API 测试（无需本地 GPU）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用前准备:
  1. 打开 https://cloud.siliconflow.cn/models?target=PaddlePaddle/PaddleOCR-VL-1.5
  2. 注册/登录后在控制台获取 API Key
  3. 通过命令行参数或环境变量传入

示例:
  python test_paddleocr_remote.py --demo
  python test_paddleocr_remote.py --image scan.png
  python test_paddleocr_remote.py --pdf contract.pdf
  python test_paddleocr_remote.py --dir ./docs
  python test_paddleocr_remote.py --image a.png --image b.jpg --pdf c.pdf
        """,
    )

    # 输入源（可组合使用）
    p.add_argument("--image", action="append", default=[], help="本地图片路径（可多次指定）")
    p.add_argument("--pdf",   action="append", default=[], help="本地 PDF 路径（可多次指定）")
    p.add_argument("--dir",   type=str, default=None, help="批量识别目录下所有图片和 PDF")
    p.add_argument("--demo",  action="store_true", help="使用官方 demo 图片快速测试")

    # API 凭证
    p.add_argument("--api-key", type=str, default=DEFAULT_API_KEY,
                   help="硅基流动 API Key")

    # 输出
    p.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="结果输出目录")

    return p.parse_args()


def main():
    args = parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = args.output_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 如果什么都没指定，默认跑 demo
    has_input = args.image or args.pdf or args.dir or args.demo
    if not has_input:
        log.info("未指定输入，默认使用 --demo 模式")
        args.demo = True

    print_banner("PaddleOCR-VL-1.5 硅基流动识别测试")
    print(f"  模型: {MODEL}")
    print(f"  来源: https://cloud.siliconflow.cn/models?target=PaddlePaddle/PaddleOCR-VL-1.5")
    print(f"  方式: 硅基流动 API (免费调用)")
    print(f"  输出: {os.path.abspath(OUTPUT_DIR)}")

    # 初始化客户端
    try:
        client = PaddleOCRRemote(args.api_key)
    except ValueError as e:
        print(f"\n⚠️  {e}")
        sys.exit(1)

    # 执行测试
    if args.demo:
        run_demo_test(client)

    local_files = list(args.image) + list(args.pdf)
    if local_files:
        # 校验文件存在
        for f in local_files:
            if not os.path.exists(f):
                log.error(f"文件不存在: {f}")
                sys.exit(1)
        run_file_test(client, local_files)

    if args.dir:
        if not os.path.isdir(args.dir):
            log.error(f"目录不存在: {args.dir}")
            sys.exit(1)
        run_dir_test(client, args.dir)


if __name__ == "__main__":
    main()