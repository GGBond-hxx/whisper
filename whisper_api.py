import whisper
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import os
import uuid
import shutil
import requests
import uvicorn

app = FastAPI(title="Whisper Unified API")

# --- 1. 模型加载与配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FP16_RUN = True if DEVICE == "cuda" else False
MODEL_SIZE = "large-v3" # 保持你之前的设置

print(f"🔄 正在加载模型: {MODEL_SIZE} | 设备: {DEVICE} | FP16: {FP16_RUN}")
model = whisper.load_model(MODEL_SIZE, device=DEVICE)
print("✅ 模型加载完成，服务已就绪！")

# --- 2. 辅助函数 ---
def cleanup_file(path: str):
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print(f"清理文件失败: {e}")

# --- 3. 统一接口定义 ---
@app.post("/transcribe")
async def transcribe_unified(
    file: UploadFile = File(None),  # 变为可选参数
    url: str = Form(None),          # 变为可选参数，使用 Form 读取表单数据
    language: str = Form("zh")      # 可选参数，指定语言
):
    # 0. 参数校验：必须二选一
    if not file and not url:
        raise HTTPException(status_code=400, detail="请提供 file (文件) 或 url (链接)")

    # 生成临时文件名
    temp_filename = f"temp_{uuid.uuid4()}"
    # 如果是文件上传，保留后缀名以防万一；如果是URL，ffmpeg通常能自动识别，暂不加后缀
    if file:
        temp_filename += os.path.splitext(file.filename)[1]
    
    source_type = "unknown"

    try:
        # --- 分支 A: 如果有 URL，优先处理 URL ---
        if url:
            source_type = "url"
            print(f"⬇️ 检测到 URL，正在下载: {url}")
            try:
                response = requests.get(url, stream=True, timeout=60)
                if response.status_code != 200:
                    raise HTTPException(status_code=400, detail=f"URL 下载失败，状态码: {response.status_code}")
                
                with open(temp_filename, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"URL 下载异常: {str(e)}")

        # --- 分支 B: 如果没有 URL，则处理上传的文件 ---
        elif file:
            source_type = "file"
            print(f"📂 检测到文件上传: {file.filename}")
            with open(temp_filename, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

        # --- 统一识别逻辑 ---
        print(f"🎧 开始识别 ({source_type})...")
        
        # 调用模型
        result = model.transcribe(
            temp_filename, 
            fp16=FP16_RUN, 
            language=language if language else None
        )

        return {
            "status": "success",
            "source_type": source_type, # 告诉调用者是哪种方式
            "input_source": url if url else file.filename,
            "text": result["text"].strip(),
            "language": result["language"]
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"内部错误: {str(e)}")
    
    finally:
        # 清理临时文件
        cleanup_file(temp_filename)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)