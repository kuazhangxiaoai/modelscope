from starlette.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import uvicorn
from loguru import logger
import sys
import math
from pathlib import Path

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logger.remove()

logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
           "<level>{level}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
           "<level>{message}</level>",
    level="INFO",
)

logger.add(
    LOG_DIR / "app_{time:YYYY-MM-DD}.log",
    rotation="1 day",         # 每天生成一个新日志
    retention="7 days",       # 仅保留 7 天日志
    encoding="utf-8",
    enqueue=True,             # 多线程/多进程安全写入
    backtrace=True,           # 出错时显示完整堆栈
    diagnose=True,            # 显示变量值（调试时非常有用）
    level="DEBUG",
)

LOGGER = logger

task = Tasks.sentence_similarity
model = '/media/yanggang/847C02507C023D84/python_workspace/modelscope/run/output'
inputs = ('北京市东城区金鱼池中街1号院1号楼1单元622室', '北京市海淀区一号院1号楼')
app = FastAPI(title="geomatch")

pipeline_ins = pipeline(
    task=task, model=model, model_revision='v1.2.0')
results = pipeline_ins(inputs)

@app.get("/test/helloworld")
async def test():
    return {"message": "helloworld"}

@app.on_event("startup")
async def startup_event():
    LOGGER.info("The Grapher begins")

@app.on_event("shutdown")
async def shutdown_event():
    LOGGER.info("The Grapher shutdown")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/bism/geomatch")
async def match(addressA: str, addressB: str):
    inputs = (addressA, addressB)
    results = pipeline_ins(inputs)
    max_score_index = results['scores'].index(max(results['scores']))
    label = results['labels'][max_score_index]
    result_obj = {"labels": label}
    for score, label in zip(results['scores'], results['labels']):
        result_obj[label] = score
    return result_obj


if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8088)

