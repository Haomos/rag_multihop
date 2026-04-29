# -*- coding: utf-8 -*-
"""
测试 Marker PDF 解析
"""
import sys
sys.path.insert(0, '.')

print("正在导入 marker...")
try:
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict
    from marker.output import text_from_rendered
    print("[OK] Marker 导入成功")
except Exception as e:
    print(f"[FAIL] Marker 导入失败: {e}")
    sys.exit(1)

print("\n正在加载模型（首次运行会下载，请耐心等待）...")
try:
    # 这一步会自动下载模型
    models = create_model_dict()
    print("[OK] 模型加载成功")
except Exception as e:
    print(f"[FAIL] 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nMarker 准备就绪！")
